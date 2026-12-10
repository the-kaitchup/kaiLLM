// SPDX-License-Identifier: Apache-2.0
// Inkling glue kernels for AMD RDNA 3 GPUs (ROCm, gfx11).  This translation unit includes inkling_glue_cuda.cu
// unchanged (its kernels are exported from this library as well) and adds:
//   1. inkling_ctrl_fused_rdna: the fused loop controllers with an output kernel that sums in registers.
//      ctrl_out_fused_kernel reduces every (row, token) dot product across a wave, 80 lane exchanges per thread at one
//      token; an exchange is a pass through shared-memory hardware on these GPUs and the kernel is bound by them.
//      Here a thread owns one output element and accumulates its two rank-64 dot products itself, in the order of
//      the rank index for every token count, so a token's result does not depend on the tokens beside it.
//   2. inkling_gate_attn_q8_1_rdna[_f16]: gate_attn_3072_kernel with the GGUF matvec kernels' q8_1 quantization of
//      its output in the same launch (8 lanes hold a block of 32 values; the block sum in quantize_q8_1's order).
//   3. inkling_q2_32_gemv_rdna[_f16]: a 2-bit (per-32 scale and offset) matvec for the speculative drafter's own
//      output head; each weight block is unpacked once for up to 4 vectors, every vector in the order it has alone.
#include "inkling_glue_cuda.cu"

#if !defined(__HIP_PLATFORM_AMD__)
#error "inkling_glue_rdna.cu is built with hipcc for AMD GPUs only"
#endif

namespace {

// Grid (2304 / B, N_CTRL), B threads (ctrl_out_block(): one wave a workgroup by default): thread = one of the 2304
// output elements of controller j, for all T tokens.  Every thread reads its own 64-wide gain and forget rows, so the
// launch is bound by how many compute units read memory: 9 workgroups of 8 waves use 9 of them, 72 of one wave 72.
// The sums are per thread: the same bits for every B.
template <typename WType, int N_CTRL, int MAX_T>
__global__ void __launch_bounds__(256)
ctrl_out_rdna_kernel(const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
                     const float* __restrict__ msg, const float* __restrict__ g_in,
                     const WType* __restrict__ gain0, const WType* __restrict__ gain1, const WType* __restrict__ gain2,
                     const WType* __restrict__ forg0, const WType* __restrict__ forg1, const WType* __restrict__ forg2,
                     float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
                     int T, int cur0_st, int cur1_st, int cur2_st, int msg_st, int msg_slot_off) {
  __shared__ float sg[MAX_T * 64];
  const int j = blockIdx.y;    // 0 .. N_CTRL - 1
  const int tid = threadIdx.x; // 0 .. B - 1
  const int d = blockIdx.x * blockDim.x + tid;

  for (int idx = tid; idx < T * 64; idx += blockDim.x) {
    sg[idx] = g_in[size_t(j) * T * 64 + idx];
  }
  __syncthreads();

  const WType* gain = (j == 0) ? gain0 : (j == 1 ? gain1 : gain2);
  const WType* forg = (j == 0) ? forg0 : (j == 1 ? forg1 : forg2);
  const float* cur_base = (j == 0) ? cur0 : (j == 1 ? cur1 : cur2);
  const int cur_st = (j == 0) ? cur0_st : (j == 1 ? cur1_st : cur2_st);
  float* out_base = (j == 0) ? out0 : (j == 1 ? out1 : out2);

  float acc_g[MAX_T], acc_f[MAX_T];
#pragma unroll
  for (int t = 0; t < MAX_T; ++t) {
    acc_g[t] = 0.f;
    acc_f[t] = 0.f;
  }
#pragma unroll
  for (int k = 0; k < 64; k += 8) {
    float ga[8], fo[8];
    if constexpr (std::is_same_v<WType, __nv_bfloat16>) {
      load8_bf16(gain + size_t(d) * 64 + k, ga);
      load8_bf16(forg + size_t(d) * 64 + k, fo);
    } else {
      load8_f32(gain + size_t(d) * 64 + k, ga);
      load8_f32(forg + size_t(d) * 64 + k, fo);
    }
    if constexpr (MAX_T <= 3) {
#pragma unroll
      for (int t = 0; t < MAX_T; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float g = sg[t * 64 + k + i];
          acc_g[t] = fmaf(ga[i], g, acc_g[t]);
          acc_f[t] = fmaf(fo[i], g, acc_f[t]);
        }
      }
    } else if constexpr (MAX_T <= 8) {
#pragma unroll
      for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float g = sg[t * 64 + k + i];
            acc_g[t] = fmaf(ga[i], g, acc_g[t]);
            acc_f[t] = fmaf(fo[i], g, acc_f[t]);
          }
        }
      }
    } else {
      for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float g = sg[t * 64 + k + i];
          acc_g[t] = fmaf(ga[i], g, acc_g[t]);
          acc_f[t] = fmaf(fo[i], g, acc_f[t]);
        }
      }
    }
  }
  for (int t = 0; t < T; ++t) {
    const float ga = tanhf(acc_g[t]);
    const float fo = tanhf(acc_f[t]);
    const float c = cur_base[size_t(t) * cur_st + d];
    const float m = msg[size_t(t) * msg_st + size_t(msg_slot_off + j) * 2304 + d];
    out_base[size_t(t) * 2304 + d] = c - fo * c + ga * m;
  }
}

// ctrl_out_rdna_kernel with 8 lanes an output element (KAILLM_INKLING_CTRL_OUT_LANES=1, up to 32 tokens): lane `sub` of
// element d loads the 8 gain and 8 forget weights d * 64 + 8 sub .. + 7 (one contiguous 64-byte or 32-byte piece of
// the row each) and sums its 8 products; the 8 partial sums meet through three wave exchanges.  Grid (72, N_CTRL), 256
// threads.  8 times the threads read each a 64th of what a thread of ctrl_out_rdna_kernel reads one after the other;
// the sums are in another order (8 sequential products a lane, then a tree), so the output can differ in the last
// bits from ctrl_out_rdna_kernel's and from the tiled kernel's above 32 tokens (opt-in for measurements).
template <typename WType, int N_CTRL, int MAX_T>
__global__ void __launch_bounds__(256)
ctrl_out_lanes_rdna_kernel(const float* __restrict__ cur0, const float* __restrict__ cur1,
                           const float* __restrict__ cur2, const float* __restrict__ msg,
                           const float* __restrict__ g_in, const WType* __restrict__ gain0,
                           const WType* __restrict__ gain1, const WType* __restrict__ gain2,
                           const WType* __restrict__ forg0, const WType* __restrict__ forg1,
                           const WType* __restrict__ forg2, float* __restrict__ out0, float* __restrict__ out1,
                           float* __restrict__ out2, int T, int cur0_st, int cur1_st, int cur2_st, int msg_st,
                           int msg_slot_off) {
  __shared__ float sg[MAX_T * 64];
  const int j = blockIdx.y;
  const int tid = threadIdx.x;
  const int d = blockIdx.x * 32 + (tid >> 3), k = (tid & 7) * 8;
  for (int idx = tid; idx < T * 64; idx += 256) {
    sg[idx] = g_in[size_t(j) * T * 64 + idx];
  }
  __syncthreads();
  const WType* gain = (j == 0) ? gain0 : (j == 1 ? gain1 : gain2);
  const WType* forg = (j == 0) ? forg0 : (j == 1 ? forg1 : forg2);
  const float* cur_base = (j == 0) ? cur0 : (j == 1 ? cur1 : cur2);
  const int cur_st = (j == 0) ? cur0_st : (j == 1 ? cur1_st : cur2_st);
  float* out_base = (j == 0) ? out0 : (j == 1 ? out1 : out2);
  float ga[8], fo[8];
  if constexpr (std::is_same_v<WType, __nv_bfloat16>) {
    load8_bf16(gain + size_t(d) * 64 + k, ga);
    load8_bf16(forg + size_t(d) * 64 + k, fo);
  } else {
    load8_f32(gain + size_t(d) * 64 + k, ga);
    load8_f32(forg + size_t(d) * 64 + k, fo);
  }
  for (int t = 0; t < T; ++t) {
    float ag = 0.f, af = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float g = sg[t * 64 + k + i];
      ag = fmaf(ga[i], g, ag);
      af = fmaf(fo[i], g, af);
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
      ag += __shfl_xor_sync(0xffffffffu, ag, o);
      af += __shfl_xor_sync(0xffffffffu, af, o);
    }
    if (k == 0) {
      const float gv = tanhf(ag);
      const float fv = tanhf(af);
      const float c = cur_base[size_t(t) * cur_st + d];
      const float m = msg[size_t(t) * msg_st + size_t(msg_slot_off + j) * 2304 + d];
      out_base[size_t(t) * 2304 + d] = c - fv * c + gv * m;
    }
  }
}

// Tiled prefill loop controllers for T > 32 (blockIdx.z slices T into independent chunks; exact same per-token
// arithmetic and reduction order as T = 1 decode).
template <typename WType, int N_CTRL, int CHUNK_T>
__global__ void __launch_bounds__(288)
ctrl_down_tiled_rdna_kernel(const float* __restrict__ cur0, const float* __restrict__ cur1,
                            const float* __restrict__ cur2, const float* __restrict__ msg,
                            const WType* __restrict__ down0, const WType* __restrict__ down1,
                            const WType* __restrict__ down2, float* __restrict__ g_out,
                            int T, int cur0_st, int cur1_st, int cur2_st, int msg_st, int msg_slot_off, float eps) {
  __shared__ float sm_c[9][CHUNK_T], sm_m[9][CHUNK_T], sm_sc[9][CHUNK_T], sm_sm[9][CHUNK_T];
  const int r = blockIdx.x;    // 0..63
  const int j = blockIdx.y;    // 0 .. N_CTRL - 1
  const int t_base = blockIdx.z * CHUNK_T;
  const int t_cnt = min(CHUNK_T, T - t_base);
  if (t_cnt <= 0) return;

  const int tid = threadIdx.x; // 0..287
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = tid * 8;

  const WType* down = (j == 0) ? down0 : (j == 1 ? down1 : down2);
  float wc[8], wm[8];
  if constexpr (std::is_same_v<WType, __nv_bfloat16>) {
    load8_bf16(down + size_t(r) * 4608 + d0, wc);
    load8_bf16(down + size_t(r) * 4608 + 2304 + d0, wm);
  } else {
    load8_f32(down + size_t(r) * 4608 + d0, wc);
    load8_f32(down + size_t(r) * 4608 + 2304 + d0, wm);
  }

  const float* cur_base = (j == 0) ? cur0 : (j == 1 ? cur1 : cur2);
  const int cur_st = (j == 0) ? cur0_st : (j == 1 ? cur1_st : cur2_st);

  for (int t = 0; t < t_cnt; ++t) {
    float cv[8], mv[8];
    load8_f32(cur_base + size_t(t_base + t) * cur_st + d0, cv);
    load8_f32(msg + size_t(t_base + t) * msg_st + size_t(msg_slot_off + j) * 2304 + d0, mv);
    float dc = 0.f, dm = 0.f, sc = 0.f, smv = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dc = fmaf(wc[i], cv[i], dc);
      dm = fmaf(wm[i], mv[i], dm);
      sc = fmaf(cv[i], cv[i], sc);
      smv = fmaf(mv[i], mv[i], smv);
    }
    dc = warp_sum(dc);
    dm = warp_sum(dm);
    sc = warp_sum(sc);
    smv = warp_sum(smv);
    if (lane == 0) {
      sm_c[warp][t] = dc;
      sm_m[warp][t] = dm;
      sm_sc[warp][t] = sc;
      sm_sm[warp][t] = smv;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < t_cnt) {
    float tc = 0.f, tm = 0.f, tsc = 0.f, tsm = 0.f;
#pragma unroll
    for (int ww = 0; ww < 9; ++ww) {
      tc += sm_c[ww][lane];
      tm += sm_m[ww][lane];
      tsc += sm_sc[ww][lane];
      tsm += sm_sm[ww][lane];
    }
    const float inv_c = rsqrtf(tsc * (1.0f / 2304.0f) + eps);
    const float inv_m = rsqrtf(tsm * (1.0f / 2304.0f) + eps);
    g_out[(size_t(j) * T + t_base + lane) * 64 + r] = tc * inv_c + tm * inv_m;
  }
}

template <typename WType, int N_CTRL, int CHUNK_T>
__global__ void __launch_bounds__(256)
ctrl_out_tiled_rdna_kernel(const float* __restrict__ cur0, const float* __restrict__ cur1,
                           const float* __restrict__ cur2, const float* __restrict__ msg,
                           const float* __restrict__ g_in,
                           const WType* __restrict__ gain0, const WType* __restrict__ gain1,
                           const WType* __restrict__ gain2, const WType* __restrict__ forg0,
                           const WType* __restrict__ forg1, const WType* __restrict__ forg2,
                           float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
                           int T, int cur0_st, int cur1_st, int cur2_st, int msg_st, int msg_slot_off) {
  __shared__ float sg[CHUNK_T * 64];
  const int j = blockIdx.y;    // 0 .. N_CTRL - 1
  const int t_base = blockIdx.z * CHUNK_T;
  const int t_cnt = min(CHUNK_T, T - t_base);
  if (t_cnt <= 0) return;

  const int tid = threadIdx.x; // 0..255
  const int d = blockIdx.x * 256 + tid;

  const size_t g_off = (size_t(j) * T + t_base) * 64;
  for (int idx = tid; idx < t_cnt * 64; idx += 256) {
    sg[idx] = g_in[g_off + idx];
  }
  __syncthreads();

  const WType* gain = (j == 0) ? gain0 : (j == 1 ? gain1 : gain2);
  const WType* forg = (j == 0) ? forg0 : (j == 1 ? forg1 : forg2);
  const float* cur_base = (j == 0) ? cur0 : (j == 1 ? cur1 : cur2);
  const int cur_st = (j == 0) ? cur0_st : (j == 1 ? cur1_st : cur2_st);
  float* out_base = (j == 0) ? out0 : (j == 1 ? out1 : out2);

  float acc_g[CHUNK_T], acc_f[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    acc_g[t] = 0.f;
    acc_f[t] = 0.f;
  }
#pragma unroll
  for (int k = 0; k < 64; k += 8) {
    float ga[8], fo[8];
    if constexpr (std::is_same_v<WType, __nv_bfloat16>) {
      load8_bf16(gain + size_t(d) * 64 + k, ga);
      load8_bf16(forg + size_t(d) * 64 + k, fo);
    } else {
      load8_f32(gain + size_t(d) * 64 + k, ga);
      load8_f32(forg + size_t(d) * 64 + k, fo);
    }
    for (int t = 0; t < t_cnt; ++t) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float g = sg[t * 64 + k + i];
        acc_g[t] = fmaf(ga[i], g, acc_g[t]);
        acc_f[t] = fmaf(fo[i], g, acc_f[t]);
      }
    }
  }
  for (int t = 0; t < t_cnt; ++t) {
    const float ga = tanhf(acc_g[t]);
    const float fo = tanhf(acc_f[t]);
    const float c = cur_base[size_t(t_base + t) * cur_st + d];
    const float m = msg[size_t(t_base + t) * msg_st + size_t(msg_slot_off + j) * 2304 + d];
    out_base[size_t(t_base + t) * 2304 + d] = c - fo * c + ga * m;
  }
}

__device__ __forceinline__ uint32_t pack4_q8_1_glue(float a, float b, float c, float e, float d) {
  const uint32_t q0 = uint32_t(uint8_t(static_cast<int8_t>(roundf(a / d))));
  const uint32_t q1 = uint32_t(uint8_t(static_cast<int8_t>(roundf(b / d))));
  const uint32_t q2 = uint32_t(uint8_t(static_cast<int8_t>(roundf(c / d))));
  const uint32_t q3 = uint32_t(uint8_t(static_cast<int8_t>(roundf(e / d))));
  return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

// gate_attn_3072_kernel with fused ggml q8_1 quantization directly from the rounded 16-bit outputs in registers
// (8 consecutive lanes x 4 elements = 1 QK8_1 block of 32; exact mask 16, 8, 4, 2, 1 sum tree via wave-local LDS;
// 3072 is a multiple of 512 so zero padding blocks).
template <typename AttT, typename OutT>
__global__ void __launch_bounds__(256)
gate_attn_3072_q8_1_rdna_kernel(const AttT* __restrict__ att, const OutT* __restrict__ gate,
                                OutT* __restrict__ out, int32_t* __restrict__ q_out, int T) {
  __shared__ float4 sm_q[32][7];  // 3.5 KB: 32 QK8_1 blocks/CTA, grp 1..7 store 1 float4 each for exact sum tree
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total_vec = T * (3072 / 4);
  if (idx >= total_vec) return;
  const int elem = idx * 4;
  float a[4], g[4];
  if constexpr (std::is_same_v<AttT, float>) {
    const float4 fa = *reinterpret_cast<const float4*>(att + elem);
    a[0] = fa.x; a[1] = fa.y; a[2] = fa.z; a[3] = fa.w;
  } else {
    load4_16(att + elem, a);
  }
  load4_16(gate + elem, g);

  const float ov[4] = {
      a[0] / (1.0f + expf(-g[0])),
      a[1] / (1.0f + expf(-g[1])),
      a[2] / (1.0f + expf(-g[2])),
      a[3] / (1.0f + expf(-g[3])),
  };
  float qv[4];
  if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
    __nv_bfloat162 ob[2];
    ob[0] = __floats2bfloat162_rn(ov[0], ov[1]);
    ob[1] = __floats2bfloat162_rn(ov[2], ov[3]);
    *reinterpret_cast<uint2*>(out + elem) = *reinterpret_cast<const uint2*>(ob);
    const float2 f0 = __bfloat1622float2(ob[0]);
    const float2 f1 = __bfloat1622float2(ob[1]);
    qv[0] = f0.x; qv[1] = f0.y; qv[2] = f1.x; qv[3] = f1.y;
  } else {
    __half2 ob[2];
    ob[0] = __floats2half2_rn(ov[0], ov[1]);
    ob[1] = __floats2half2_rn(ov[2], ov[3]);
    *reinterpret_cast<uint2*>(out + elem) = *reinterpret_cast<const uint2*>(ob);
    const float2 f0 = __half22float2(ob[0]);
    const float2 f1 = __half22float2(ob[1]);
    qv[0] = f0.x; qv[1] = f0.y; qv[2] = f1.x; qv[3] = f1.y;
  }

  const int ib_local = threadIdx.x >> 3;  // 0..31 within CTA
  const int grp = threadIdx.x & 7;        // 0..7 (8 consecutive lanes in one wave = 32 elems)

  float amax = fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3])));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

  if (grp > 0) {
    sm_q[ib_local][grp - 1] = make_float4(qv[0], qv[1], qv[2], qv[3]);
  }
  __syncwarp();

  const float d = amax / 127.0f;
  const uint32_t p0 = (amax != 0.0f) ? pack4_q8_1_glue(qv[0], qv[1], qv[2], qv[3], d) : 0u;
  const int ib = idx >> 3;
  int32_t* blk = q_out + int64_t(ib) * 9;
  blk[1 + grp] = int32_t(p0);
  if (grp == 0) {
    const float4 g1 = sm_q[ib_local][0], g2 = sm_q[ib_local][1], g3 = sm_q[ib_local][2];
    const float4 g4 = sm_q[ib_local][3], g5 = sm_q[ib_local][4], g6 = sm_q[ib_local][5], g7 = sm_q[ib_local][6];
    const float s0 = ((qv[0] + g4.x) + (g2.x + g6.x)) + ((g1.x + g5.x) + (g3.x + g7.x));
    const float s1 = ((qv[1] + g4.y) + (g2.y + g6.y)) + ((g1.y + g5.y) + (g3.y + g7.y));
    const float s2 = ((qv[2] + g4.z) + (g2.z + g6.z)) + ((g1.z + g5.z) + (g3.z + g7.z));
    const float s3 = ((qv[3] + g4.w) + (g2.w + g6.w)) + ((g1.w + g5.w) + (g3.w + g7.w));
    const float sum = (s0 + s2) + (s1 + s3);
    __half ds_h[2] = {__float2half(d), __float2half(sum)};
    int32_t ds_bits;
    __builtin_memcpy(&ds_bits, ds_h, sizeof(ds_bits));
    blk[0] = ds_bits;
  }
}

template <typename T16>
int run_gate_attn_q8_1_rdna(const void* att, int att_is_16, const void* gate, void* out, void* q_out,
                            int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
  const int blocks = (T * (3072 / 4) + 255) / 256;
  if (att_is_16) {
    gate_attn_3072_q8_1_rdna_kernel<T16, T16><<<dim3(blocks), dim3(256), 0, stream>>>(
        reinterpret_cast<const T16*>(att), reinterpret_cast<const T16*>(gate),
        reinterpret_cast<T16*>(out), reinterpret_cast<int32_t*>(q_out), T);
    return int(cudaGetLastError());
  }
  gate_attn_3072_q8_1_rdna_kernel<float, T16><<<dim3(blocks), dim3(256), 0, stream>>>(
      reinterpret_cast<const float*>(att), reinterpret_cast<const T16*>(gate),
      reinterpret_cast<T16*>(out), reinterpret_cast<int32_t*>(q_out), T);
  return int(cudaGetLastError());
}

}  // namespace

// Threads a workgroup of ctrl_out_rdna_kernel: KAILLM_INKLING_CTRL_OUT_BLOCK = 32 (default), 64, 128 or 256.
static int ctrl_out_block() {
  const char* env = std::getenv("KAILLM_INKLING_CTRL_OUT_BLOCK");
  const int b = env ? std::atoi(env) : 32;
  return (b == 64 || b == 128 || b == 256) ? b : 32;
}

// KAILLM_INKLING_CTRL_OUT_LANES=1: ctrl_out_lanes_rdna_kernel
static bool ctrl_out_lanes() {
  const char* env = std::getenv("KAILLM_INKLING_CTRL_OUT_LANES");
  return env && env[0] == '1';
}

// inkling_ctrl_fused's arguments and result; ctrl_down_fused_kernel as it stands, then ctrl_out_rdna_kernel.
extern "C" int inkling_ctrl_fused_rdna(int n_ctrl, int w_is_bf16,
                                       const void* cur0, const void* cur1, const void* cur2,
                                       const void* msg,
                                       const void* down0, const void* down1, const void* down2,
                                       const void* gain0, const void* gain1, const void* gain2,
                                       const void* forg0, const void* forg1, const void* forg2,
                                       void* g_ws, void* out0, void* out1, void* out2,
                                       int T, int cur0_st, int cur1_st, int cur2_st, int msg_st,
                                       int msg_slot_off, float eps, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || (n_ctrl != 1 && n_ctrl != 3)) return int(cudaErrorInvalidValue);
  auto c0 = reinterpret_cast<const float*>(cur0);
  auto c1 = reinterpret_cast<const float*>(cur1);
  auto c2 = reinterpret_cast<const float*>(cur2);
  auto mp = reinterpret_cast<const float*>(msg);
  auto gp = reinterpret_cast<float*>(g_ws);
  auto o0 = reinterpret_cast<float*>(out0);
  auto o1 = reinterpret_cast<float*>(out1);
  auto o2 = reinterpret_cast<float*>(out2);

#define LAUNCH_CTRL_RDNA(WT, NC, MT) do { \
    auto d0 = reinterpret_cast<const WT*>(down0); \
    auto d1 = reinterpret_cast<const WT*>(NC == 3 ? down1 : down0); \
    auto d2 = reinterpret_cast<const WT*>(NC == 3 ? down2 : down0); \
    auto ga0 = reinterpret_cast<const WT*>(gain0); \
    auto ga1 = reinterpret_cast<const WT*>(NC == 3 ? gain1 : gain0); \
    auto ga2 = reinterpret_cast<const WT*>(NC == 3 ? gain2 : gain0); \
    auto f0 = reinterpret_cast<const WT*>(forg0); \
    auto f1 = reinterpret_cast<const WT*>(NC == 3 ? forg1 : forg0); \
    auto f2 = reinterpret_cast<const WT*>(NC == 3 ? forg2 : forg0); \
    int err = launch_k(ctrl_down_fused_kernel<WT, NC, MT>, dim3(64, NC), dim3(288), 0, stream, \
                       c0, c1, c2, mp, d0, d1, d2, gp, T, cur0_st, cur1_st, cur2_st, msg_st, msg_slot_off, eps); \
    if (err) return err; \
    if (ctrl_out_lanes()) \
      return launch_k(ctrl_out_lanes_rdna_kernel<WT, NC, MT>, dim3(72, NC), dim3(256), 0, stream, \
                      c0, c1, c2, mp, gp, ga0, ga1, ga2, f0, f1, f2, o0, o1, o2, \
                      T, cur0_st, cur1_st, cur2_st, msg_st, msg_slot_off); \
    const int ob = ctrl_out_block(); \
    return launch_k(ctrl_out_rdna_kernel<WT, NC, MT>, dim3(2304 / ob, NC), dim3(ob), 0, stream, \
                    c0, c1, c2, mp, gp, ga0, ga1, ga2, f0, f1, f2, o0, o1, o2, \
                    T, cur0_st, cur1_st, cur2_st, msg_st, msg_slot_off); \
  } while (0)

#define LAUNCH_CTRL_TILED_RDNA(WT, NC) do { \
    auto d0 = reinterpret_cast<const WT*>(down0); \
    auto d1 = reinterpret_cast<const WT*>(NC == 3 ? down1 : down0); \
    auto d2 = reinterpret_cast<const WT*>(NC == 3 ? down2 : down0); \
    auto ga0 = reinterpret_cast<const WT*>(gain0); \
    auto ga1 = reinterpret_cast<const WT*>(NC == 3 ? gain1 : gain0); \
    auto ga2 = reinterpret_cast<const WT*>(NC == 3 ? gain2 : gain0); \
    auto f0 = reinterpret_cast<const WT*>(forg0); \
    auto f1 = reinterpret_cast<const WT*>(NC == 3 ? forg1 : forg0); \
    auto f2 = reinterpret_cast<const WT*>(NC == 3 ? forg2 : forg0); \
    int err = launch_k(ctrl_down_tiled_rdna_kernel<WT, NC, 32>, dim3(64, NC, (T + 31) / 32), dim3(288), 0, stream, \
                       c0, c1, c2, mp, d0, d1, d2, gp, T, cur0_st, cur1_st, cur2_st, msg_st, msg_slot_off, eps); \
    if (err) return err; \
    return launch_k(ctrl_out_tiled_rdna_kernel<WT, NC, 16>, dim3(9, NC, (T + 15) / 16), dim3(256), 0, stream, \
                    c0, c1, c2, mp, gp, ga0, ga1, ga2, f0, f1, f2, o0, o1, o2, \
                    T, cur0_st, cur1_st, cur2_st, msg_st, msg_slot_off); \
  } while (0)

  if (T > 32) {
    if (w_is_bf16) {
      if (n_ctrl == 3) LAUNCH_CTRL_TILED_RDNA(__nv_bfloat16, 3);
      LAUNCH_CTRL_TILED_RDNA(__nv_bfloat16, 1);
    } else {
      if (n_ctrl == 3) LAUNCH_CTRL_TILED_RDNA(float, 3);
      LAUNCH_CTRL_TILED_RDNA(float, 1);
    }
  }

  if (w_is_bf16) {
    if (n_ctrl == 3) {
      if (T <= 1) LAUNCH_CTRL_RDNA(__nv_bfloat16, 3, 1);
      if (T == 2) LAUNCH_CTRL_RDNA(__nv_bfloat16, 3, 2);
      if (T == 3) LAUNCH_CTRL_RDNA(__nv_bfloat16, 3, 3);
      if (T <= 4) LAUNCH_CTRL_RDNA(__nv_bfloat16, 3, 4);
      if (T <= 8) LAUNCH_CTRL_RDNA(__nv_bfloat16, 3, 8);
      if (T <= 16) LAUNCH_CTRL_RDNA(__nv_bfloat16, 3, 16);
      LAUNCH_CTRL_RDNA(__nv_bfloat16, 3, 32);
    } else {
      if (T <= 1) LAUNCH_CTRL_RDNA(__nv_bfloat16, 1, 1);
      if (T == 2) LAUNCH_CTRL_RDNA(__nv_bfloat16, 1, 2);
      if (T == 3) LAUNCH_CTRL_RDNA(__nv_bfloat16, 1, 3);
      if (T <= 4) LAUNCH_CTRL_RDNA(__nv_bfloat16, 1, 4);
      if (T <= 8) LAUNCH_CTRL_RDNA(__nv_bfloat16, 1, 8);
      if (T <= 16) LAUNCH_CTRL_RDNA(__nv_bfloat16, 1, 16);
      LAUNCH_CTRL_RDNA(__nv_bfloat16, 1, 32);
    }
  } else {
    if (n_ctrl == 3) {
      if (T <= 1) LAUNCH_CTRL_RDNA(float, 3, 1);
      if (T == 2) LAUNCH_CTRL_RDNA(float, 3, 2);
      if (T == 3) LAUNCH_CTRL_RDNA(float, 3, 3);
      if (T <= 4) LAUNCH_CTRL_RDNA(float, 3, 4);
      if (T <= 8) LAUNCH_CTRL_RDNA(float, 3, 8);
      if (T <= 16) LAUNCH_CTRL_RDNA(float, 3, 16);
      LAUNCH_CTRL_RDNA(float, 3, 32);
    } else {
      if (T <= 1) LAUNCH_CTRL_RDNA(float, 1, 1);
      if (T == 2) LAUNCH_CTRL_RDNA(float, 1, 2);
      if (T == 3) LAUNCH_CTRL_RDNA(float, 1, 3);
      if (T <= 4) LAUNCH_CTRL_RDNA(float, 1, 4);
      if (T <= 8) LAUNCH_CTRL_RDNA(float, 1, 8);
      if (T <= 16) LAUNCH_CTRL_RDNA(float, 1, 16);
      LAUNCH_CTRL_RDNA(float, 1, 32);
    }
  }
#undef LAUNCH_CTRL_RDNA
#undef LAUNCH_CTRL_TILED_RDNA
}

extern "C" int inkling_gate_attn_q8_1_rdna(const void* att, int att_is_16, const void* gate, void* out,
                                           void* q_out, int T, void* stream_pointer) {
  return run_gate_attn_q8_1_rdna<__nv_bfloat16>(att, att_is_16, gate, out, q_out, T, stream_pointer);
}

extern "C" int inkling_gate_attn_q8_1_rdna_f16(const void* att, int att_is_16, const void* gate, void* out,
                                               void* q_out, int T, void* stream_pointer) {
  return run_gate_attn_q8_1_rdna<__half>(att, att_is_16, gate, out, q_out, T, stream_pointer);
}

namespace {

struct Q8_1BlockRdna {
  __half2 ds;
  int8_t qs[32];
};
static_assert(sizeof(Q8_1BlockRdna) == 36, "block_q8_1 layout mismatch");

// 2-bit asymmetric per-32 GEMV for RDNA (wave32, 4 waves/CTA = 4 rows/CTA):
//   qs2: [N, nb] uint2   (8 bytes per 32-weight block; 2-bit codes in {0,1,2,3} packed by 4-element slice)
//   dm:  [N, nb] __half2 (dm.x = scale d, dm.y = offset m; w ~= m + d * q)
//   yv:  [M, y_stride] Q8_1BlockRdna (from ggml_quantize_q8_1; y_stride = ((K + 511) / 512 * 512) / 32)
//   out: [M, N] T16 (__nv_bfloat16 or __half)
// Unpacks each weight block once across NV = 1..4 activation rows while preserving exact NV = 1 summation order.
template <typename T16, int NV>
__global__ void __launch_bounds__(128)
q2_32_gemv_rdna_kernel(const uint2* __restrict__ qs2, const __half2* __restrict__ dm,
                       const Q8_1BlockRdna* __restrict__ yv, T16* __restrict__ out,
                       int nb, int y_stride, int N, int M, int vec0) {
  const int row = blockIdx.x * 4 + threadIdx.y;
  const int vec = vec0 + blockIdx.y * NV;
  if (row >= N || vec + NV > M) return;

  const int lane = threadIdx.x;
  const size_t row_off = size_t(row) * nb;

  float tmp[NV];
#pragma unroll
  for (int v = 0; v < NV; ++v) tmp[v] = 0.0f;

  for (int b = lane; b < nb; b += 32) {
    const uint2 w = qs2[row_off + b];
    const float2 dmf = __half22float2(dm[row_off + b]);
    const int qa0 = (w.x >> 0) & 0x03030303;
    const int qa1 = (w.x >> 2) & 0x03030303;
    const int qa2 = (w.x >> 4) & 0x03030303;
    const int qa3 = (w.x >> 6) & 0x03030303;
    const int qb0 = (w.y >> 0) & 0x03030303;
    const int qb1 = (w.y >> 2) & 0x03030303;
    const int qb2 = (w.y >> 4) & 0x03030303;
    const int qb3 = (w.y >> 6) & 0x03030303;
#pragma unroll
    for (int v = 0; v < NV; ++v) {
      const Q8_1BlockRdna* y = &yv[size_t(vec + v) * y_stride + b];
      const int* yq = reinterpret_cast<const int*>(y->qs);
      int s = __dp4a(qa0, yq[0], 0);
      s = __dp4a(qa1, yq[1], s);
      s = __dp4a(qa2, yq[2], s);
      s = __dp4a(qa3, yq[3], s);
      s = __dp4a(qb0, yq[4], s);
      s = __dp4a(qb1, yq[5], s);
      s = __dp4a(qb2, yq[6], s);
      s = __dp4a(qb3, yq[7], s);
      const float2 dsf = __half22float2(y->ds);
      tmp[v] += dmf.x * (float(s) * dsf.x) + dmf.y * dsf.y;
    }
  }

#pragma unroll
  for (int v = 0; v < NV; ++v) {
    const float sum = warp_sum(tmp[v]);
    if (lane == 0) {
      out[size_t(vec + v) * N + row] = f32_to_16<T16>(sum);
    }
  }
}

template <typename T16>
int run_q2_32_gemv_rdna(const void* qs, const void* dm, const void* y_q8_1, void* out,
                        int K, int N, int M, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (M < 1 || N < 1 || K < 32 || (K % 32) != 0) return int(cudaErrorInvalidValue);
  const int nb = K / 32;
  const int y_stride = ((K + 511) / 512 * 512) / 32;
  const int grid_x = (N + 3) / 4;
  const dim3 block(32, 4, 1);
  auto qs2 = reinterpret_cast<const uint2*>(qs);
  auto dmp = reinterpret_cast<const __half2*>(dm);
  auto yv = reinterpret_cast<const Q8_1BlockRdna*>(y_q8_1);
  auto op = reinterpret_cast<T16*>(out);

  const int chunks4 = M / 4;
  if (chunks4 > 0) {
    int err = launch_plain(q2_32_gemv_rdna_kernel<T16, 4>, dim3(grid_x, chunks4, 1), block, 0, stream,
                           qs2, dmp, yv, op, nb, y_stride, N, M, 0);
    if (err) return err;
  }
  const int rem = M - chunks4 * 4;
  const int vec0 = chunks4 * 4;
  if (rem == 1) {
    return launch_plain(q2_32_gemv_rdna_kernel<T16, 1>, dim3(grid_x, 1, 1), block, 0, stream,
                        qs2, dmp, yv, op, nb, y_stride, N, M, vec0);
  }
  if (rem == 2) {
    return launch_plain(q2_32_gemv_rdna_kernel<T16, 2>, dim3(grid_x, 1, 1), block, 0, stream,
                        qs2, dmp, yv, op, nb, y_stride, N, M, vec0);
  }
  if (rem == 3) {
    return launch_plain(q2_32_gemv_rdna_kernel<T16, 3>, dim3(grid_x, 1, 1), block, 0, stream,
                        qs2, dmp, yv, op, nb, y_stride, N, M, vec0);
  }
  return int(cudaSuccess);
}

}  // namespace

extern "C" int inkling_q2_32_gemv_rdna(const void* qs, const void* dm, const void* y_q8_1, void* out,
                                       int K, int N, int M, void* stream_pointer) {
  return run_q2_32_gemv_rdna<__nv_bfloat16>(qs, dm, y_q8_1, out, K, N, M, stream_pointer);
}

extern "C" int inkling_q2_32_gemv_rdna_f16(const void* qs, const void* dm, const void* y_q8_1, void* out,
                                           int K, int N, int M, void* stream_pointer) {
  return run_q2_32_gemv_rdna<__half>(qs, dm, y_q8_1, out, K, N, M, stream_pointer);
}

// ============================================================================
// 4. The MoE router in two launches: rms_pair_2304_kernel, then the router GEMV and the exact top-8 in one kernel
// ============================================================================
// router_gemv_128_kernel's 128 blocks as they are; the block that finishes last (an agent-scope counter, which that
// block sets back to 0 for the next launch) then runs router_topk8_128_kernel's selection for every token, one wave a
// token.  The same sums, the same selection, tie-break and weight fold: the same ids and weights, one launch less.
namespace {

__device__ __forceinline__ void router_topk8_token(const float* __restrict__ probs, const float* __restrict__ sel,
                                                   int* __restrict__ out_ids, float* __restrict__ out_w,
                                                   float w_scale, int t, int lane) {
  float sv[4], pv[4];
  int idv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = lane * 4 + i;
    sv[i] = sel[t * 128 + e];
    pv[i] = probs[t * 128 + e];
    idv[i] = e;
  }
  int top_ids[8];
  float top_p[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float best_v = sv[0];
    int best_i = idv[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      if (sv[i] > best_v) {
        best_v = sv[i];
        best_i = idv[i];
      }
    }
    float w_v = best_v;
    int w_i = best_i;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, w_v, off);
      const int oi = __shfl_xor_sync(0xffffffffu, w_i, off);
      if (ov > w_v || (ov == w_v && oi < w_i)) {
        w_v = ov;
        w_i = oi;
      }
    }
    const int win_lane = w_i >> 2;
    const int win_slot = w_i & 3;
    float my_p = (win_slot == 0) ? pv[0] : (win_slot == 1 ? pv[1] : (win_slot == 2 ? pv[2] : pv[3]));
    float win_p = __shfl_sync(0xffffffffu, my_p, win_lane);
    if (lane == win_lane) {
      if (win_slot == 0) sv[0] = -1e38f;
      else if (win_slot == 1) sv[1] = -1e38f;
      else if (win_slot == 2) sv[2] = -1e38f;
      else sv[3] = -1e38f;
    }
    top_ids[k] = w_i;
    top_p[k] = win_p;
  }
  if (lane == 0) {
    const float total = ((top_p[0] + top_p[1]) + (top_p[4] + top_p[5]))
                      + ((top_p[2] + top_p[3]) + (top_p[6] + top_p[7]));
    const float recip = float(1.0 / (double(total) + 1e-20));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      out_ids[t * 8 + k] = top_ids[k];
      out_w[t * 8 + k] = (top_p[k] * recip) * w_scale;
    }
  }
}

// router_topk8_token's selection (higher score first, a tie to the smaller expert) and weight fold with nothing but
// wave reductions: a lane holds 4 scores in registers (one 16-byte load), each of the 8 rounds reduces (score, expert)
// over the wave, and lane 0 reads the 8 winners' probabilities at the end.  No shared memory, no barrier, no
// lane-indexed shuffle: the same ids and weights.
__device__ __forceinline__ void router_topk8_token_wave(const float* __restrict__ probs, const float* __restrict__ sel,
                                                        int* __restrict__ out_ids, float* __restrict__ out_w,
                                                        float w_scale, int t, int lane) {
  const float4 s4 = *reinterpret_cast<const float4*>(sel + t * 128 + lane * 4);
  float sv[4] = {s4.x, s4.y, s4.z, s4.w};
  int top_ids[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float w_v = sv[0];
    int w_i = lane * 4;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      if (sv[i] > w_v) {
        w_v = sv[i];
        w_i = lane * 4 + i;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, w_v, off);
      const int oi = __shfl_xor_sync(0xffffffffu, w_i, off);
      if (ov > w_v || (ov == w_v && oi < w_i)) {
        w_v = ov;
        w_i = oi;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (w_i == lane * 4 + i) sv[i] = -1e38f;
    }
    top_ids[k] = w_i;
  }
  if (lane == 0) {
    float top_p[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) top_p[k] = probs[t * 128 + top_ids[k]];
    const float total = ((top_p[0] + top_p[1]) + (top_p[4] + top_p[5]))
                      + ((top_p[2] + top_p[3]) + (top_p[6] + top_p[7]));
    const float recip = float(1.0 / (double(total) + 1e-20));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      out_ids[t * 8 + k] = top_ids[k];
      out_w[t * 8 + k] = (top_p[k] * recip) * w_scale;
    }
  }
}

// KAILLM_INKLING_ROUTER_TOPK_WAVE=0: the ranked pass (up to 2 tokens) / router_topk8_token instead of
// router_topk8_token_wave
bool router_topk_wave() {
  static const bool on = [] {
    const char* env = std::getenv("KAILLM_INKLING_ROUTER_TOPK_WAVE");
    return !(env && env[0] == '0');
  }();
  return on;
}

// WAVE: the selection through router_topk8_token_wave for every T (else the ranked pass for up to 2 tokens and
// router_topk8_token above that).
template <int MAX_T, bool WAVE>
__global__ void __launch_bounds__(288)
router_gemv_topk8_128_rdna_kernel(const float* __restrict__ h, const float* __restrict__ router,
                                  const float* __restrict__ bias, float* __restrict__ probs,
                                  float* __restrict__ sel, int* __restrict__ done, int* __restrict__ out_ids,
                                  float* __restrict__ out_w, float w_scale, int T) {
  __shared__ float sm[9][MAX_T];
  __shared__ int last;
  const int e = blockIdx.x;  // 0..127
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int d0 = tid * 8;

  float rv[8];
  load8_f32(router + size_t(e) * 2304 + d0, rv);
  const float b_e = bias ? __ldg(bias + e) : 0.f;

  if constexpr (MAX_T <= 8) {
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
      if (t < T) {
        float hv[8];
        load8_f32(h + size_t(t) * 2304 + d0, hv);
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(hv[i], rv[i], s);
        const float ws = warp_sum(s);
        if (lane == 0) sm[warp][t] = ws;
      }
    }
  } else {
    for (int t = 0; t < T; ++t) {
      float hv[8];
      load8_f32(h + size_t(t) * 2304 + d0, hv);
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) s = fmaf(hv[i], rv[i], s);
      const float ws = warp_sum(s);
      if (lane == 0) sm[warp][t] = ws;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < T) {
    float tot = 0.f;
#pragma unroll
    for (int ww = 0; ww < 9; ++ww) tot += sm[ww][lane];
    const float p = 1.0f / (1.0f + expf(-tot));
    probs[lane * 128 + e] = p;
    sel[lane * 128 + e] = p + b_e;
  }
  __threadfence();  // this block's probs and sel at device scope before it is counted
  __syncthreads();
  if (tid == 0) last = atomicAdd(done, 1) == int(gridDim.x) - 1;
  __syncthreads();
  if (!last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");  // every block's probs and sel, not this CU's cached lines
  if (tid == 0) __hip_atomic_store(done, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  if constexpr (WAVE) {
    for (int t = warp; t < T; t += 9) router_topk8_token_wave(probs, sel, out_ids, out_w, w_scale, t, lane);
    return;
  }
  if (T <= 2) {
    // up to 2 tokens at once, one thread an expert: its rank among the token's 128 scores (higher first, a tie to the
    // smaller expert) is its place in router_topk8_128's selection order, so the 8 ranked first are that kernel's
    // picks in its order; their weights are folded as it folds them.  One pass instead of 8 dependent rounds.
    __shared__ float sm_sel[2][128];
    __shared__ float sm_top_p[2][8];
    __shared__ int sm_top_id[2][8];
    const int tok = tid >> 7, e = tid & 127;
    const bool on = tid < 256 && tok < T;
    if (on) sm_sel[tok][e] = sel[tok * 128 + e];
    __syncthreads();
    if (on) {
      const float v = sm_sel[tok][e];
      int rank = 0;
#pragma unroll 8
      for (int j = 0; j < 128; ++j) {
        const float o = sm_sel[tok][j];
        rank += (o > v || (o == v && j < e)) ? 1 : 0;
      }
      if (rank < 8) {
        sm_top_id[tok][rank] = e;
        sm_top_p[tok][rank] = probs[tok * 128 + e];
      }
    }
    __syncthreads();
    if (tid < T) {
      const float* top_p = sm_top_p[tid];
      const float total = ((top_p[0] + top_p[1]) + (top_p[4] + top_p[5]))
                        + ((top_p[2] + top_p[3]) + (top_p[6] + top_p[7]));
      const float recip = float(1.0 / (double(total) + 1e-20));
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        out_ids[tid * 8 + k] = sm_top_id[tid][k];
        out_w[tid * 8 + k] = (top_p[k] * recip) * w_scale;
      }
    }
    return;
  }
  for (int t = warp; t < T; t += 9) router_topk8_token(probs, sel, out_ids, out_w, w_scale, t, lane);
}

// The top-8 as its own launch, a wave a token (after router_gemv_128_kernel).
__global__ void __launch_bounds__(32)
router_topk8_wave_rdna_kernel(const float* __restrict__ probs, const float* __restrict__ sel,
                              int* __restrict__ out_ids, float* __restrict__ out_w, float w_scale) {
  router_topk8_token_wave(probs, sel, out_ids, out_w, w_scale, blockIdx.x, threadIdx.x);
}

// KAILLM_INKLING_ROUTER_SPLIT=1: router_gemv_128_kernel and router_topk8_wave_rdna_kernel as two launches instead of the
// fused kernel, whose 128 workgroups each pay a device-scope fence and an atomic on one counter (measurements).
bool router_split() {
  static const bool on = [] {
    const char* env = std::getenv("KAILLM_INKLING_ROUTER_SPLIT");
    return env && env[0] == '1';
  }();
  return on;
}

template <int MT>
int launch_router_rdna(cudaStream_t stream, const float* hf, const float* rp, const float* bp, float* pp, float* sp,
                       int* dn, int* ip, float* wp, float w_scale, int T) {
  if (router_split()) {
    const int err = launch_k(router_gemv_128_kernel<MT>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp, sp, T);
    if (err) return err;
    router_topk8_wave_rdna_kernel<<<T, 32, 0, stream>>>(pp, sp, ip, wp, w_scale);
    return int(cudaGetLastError());
  }
  return router_topk_wave()
             ? launch_k(router_gemv_topk8_128_rdna_kernel<MT, true>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp,
                        sp, dn, ip, wp, w_scale, T)
             : launch_k(router_gemv_topk8_128_rdna_kernel<MT, false>, dim3(128), dim3(288), 0, stream, hf, rp, bp,
                        pp, sp, dn, ip, wp, w_scale, T);
}

template <typename T16>
int run_rms_pair_route_rdna(const void* x, const void* norm_w, int x_stride, float eps,
                            const void* router, const void* bias, float w_scale,
                            void* h_f32, void* h_16, void* tmp_probs, void* tmp_sel, void* done,
                            void* out_ids, void* out_w, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || T > 32) return int(cudaErrorInvalidValue);
  auto hf = reinterpret_cast<float*>(h_f32);
  auto hb = reinterpret_cast<T16*>(h_16);
  int err = launch_k(rms_pair_2304_kernel<T16>, dim3(T), dim3(288), 0, stream,
                     reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(norm_w),
                     hf, hb, x_stride, eps);
  if (err) return err;
  auto rp = reinterpret_cast<const float*>(router);
  auto bp = reinterpret_cast<const float*>(bias);
  auto pp = reinterpret_cast<float*>(tmp_probs);
  auto sp = reinterpret_cast<float*>(tmp_sel);
  auto dn = reinterpret_cast<int*>(done);
  auto ip = reinterpret_cast<int*>(out_ids);
  auto wp = reinterpret_cast<float*>(out_w);
#define ROUTER_RDNA_LAUNCH(MT) launch_router_rdna<MT>(stream, hf, rp, bp, pp, sp, dn, ip, wp, w_scale, T)
  if (T <= 1) return ROUTER_RDNA_LAUNCH(1);
  if (T <= 4) return ROUTER_RDNA_LAUNCH(4);
  if (T <= 8) return ROUTER_RDNA_LAUNCH(8);
  if (T <= 16) return ROUTER_RDNA_LAUNCH(16);
  return ROUTER_RDNA_LAUNCH(32);
#undef ROUTER_RDNA_LAUNCH
}

}  // namespace

// inkling_rms_pair_route with the router GEMV and the top-8 in one launch; done: one int32 that is 0 before the first
// call (every call leaves it 0).
extern "C" int inkling_rms_pair_route_rdna(const void* x, const void* norm_w, int x_stride, float eps,
                                           const void* router, const void* bias, float w_scale,
                                           void* h_f32, void* h_16, void* tmp_probs, void* tmp_sel, void* done,
                                           void* out_ids, void* out_w, int T, void* stream_pointer) {
  return run_rms_pair_route_rdna<__nv_bfloat16>(x, norm_w, x_stride, eps, router, bias, w_scale, h_f32, h_16,
                                                tmp_probs, tmp_sel, done, out_ids, out_w, T, stream_pointer);
}

extern "C" int inkling_rms_pair_route_rdna_f16(const void* x, const void* norm_w, int x_stride, float eps,
                                               const void* router, const void* bias, float w_scale,
                                               void* h_f32, void* h_16, void* tmp_probs, void* tmp_sel, void* done,
                                               void* out_ids, void* out_w, int T, void* stream_pointer) {
  return run_rms_pair_route_rdna<__half>(x, norm_w, x_stride, eps, router, bias, w_scale, h_f32, h_16,
                                         tmp_probs, tmp_sel, done, out_ids, out_w, T, stream_pointer);
}

// ============================================================================
// 5. ffn_norm and the gate_up experts' input preparation in one launch
// ============================================================================
// rms_pair_2304_kernel (the normed rows in float32 and 16 bits) whose 9 waves then run itq_prep_fast_kernel<256>'s
// arithmetic on their own values as rounded to 16 bits (as that kernel reads them): input scale, signs, the 256-point
// Hadamard transform in registers, int8 per 32 with the pair-major layout.  Wave w holds elements 256 w .. 256 w + 255,
// lane l eight of them: prep block w's layout exactly, so the same bits as the separate prep launch.
namespace {

__device__ __forceinline__ size_t prep_pm_word(int b, int c, int nb) {
  return (size_t(c >> 5) * nb + b) * 8 + ((c >> 2) & 7);
}
__device__ __forceinline__ size_t prep_pm_scale(int b, int c, int nb) { return size_t(c >> 5) * nb + b; }

template <typename OutT>
__global__ void __launch_bounds__(288)
rms_pair_prep_2304_rdna_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y_f32, OutT* __restrict__ y_out, int x_stride, float eps,
                               const float* __restrict__ pis, const int8_t* __restrict__ su, int* __restrict__ xq,
                               float* __restrict__ xs, int nb) {
  __shared__ float sm[9];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int d0 = tid * 8;

  float wv[8];
  load8_f32(w + d0, wv);
  float pisf[8];
  if (pis) load8_f32(pis + d0, pisf);
  const uint2 sg = *reinterpret_cast<const uint2*>(su + d0);

  float xv[8];
  load8_f32(x + size_t(t) * x_stride + d0, xv);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(xv[i], xv[i], ss);
  ss = warp_sum(ss);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int ww = 0; ww < 9; ++ww) tot += sm[ww];
    sm[0] = rsqrtf(tot * (1.0f / 2304.0f) + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  float yf[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) yf[i] = xv[i] * inv * wv[i];

  float4* dst_f = reinterpret_cast<float4*>(y_f32 + size_t(t) * 2304 + d0);
  dst_f[0] = make_float4(yf[0], yf[1], yf[2], yf[3]);
  dst_f[1] = make_float4(yf[4], yf[5], yf[6], yf[7]);
  store8_16(y_out + size_t(t) * 2304 + d0, yf);

  // the prep, on the 16-bit values
  float v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
      v[i] = __bfloat162float(__float2bfloat16_rn(yf[i]));
    } else {
      v[i] = __half2float(__float2half_rn(yf[i]));
    }
  }
  if (pis) {
#pragma unroll
    for (int r = 0; r < 8; ++r) v[r] *= pisf[r];
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) v[r] *= float(int8_t(((r < 4 ? sg.x : sg.y) >> (8 * (r & 3))) & 0xffu));
#pragma unroll
  for (int h = 1; h < 8; h <<= 1)
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if ((r & h) == 0) {
        const float a = v[r], c = v[r + h];
        v[r] = a + c;
        v[r + h] = a - c;
      }
#pragma unroll
  for (int mk = 1; mk < 32; mk <<= 1) {
    const bool upper = (lane & mk) != 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float o = __shfl_xor_sync(0xffffffffu, v[r], mk);
      v[r] = upper ? o - v[r] : v[r] + o;
    }
  }
  const float norm = rsqrtf(256.f);
  float amax = 0.f;
#pragma unroll
  for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(v[r]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  const float scale = amax > 0.f ? amax / 127.f : 1.f;
  unsigned w0 = 0, w1 = 0;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    w0 |= (unsigned(__float2int_rn(v[r] / scale)) & 0xffu) << (8 * r);
    w1 |= (unsigned(__float2int_rn(v[r + 4] / scale)) & 0xffu) << (8 * r);
  }
  reinterpret_cast<uint2*>(xq)[prep_pm_word(t, d0, nb) >> 1] = make_uint2(w0, w1);
  if ((lane & 3) == 0) xs[prep_pm_scale(t, d0, nb)] = scale * norm;
}

template <typename T16>
int run_rms_pair_prep_route_rdna(const void* x, const void* norm_w, int x_stride, float eps,
                                 const void* router, const void* bias, float w_scale,
                                 void* h_f32, void* h_16, void* tmp_probs, void* tmp_sel, void* done,
                                 void* out_ids, void* out_w, int T, const void* pis, const void* su, void* xq,
                                 void* xs, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || T > 32 || su == nullptr || xq == nullptr || xs == nullptr) return int(cudaErrorInvalidValue);
  auto hf = reinterpret_cast<float*>(h_f32);
  int err = launch_k(rms_pair_prep_2304_rdna_kernel<T16>, dim3(T), dim3(288), 0, stream,
                     reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(norm_w), hf,
                     reinterpret_cast<T16*>(h_16), x_stride, eps, reinterpret_cast<const float*>(pis),
                     reinterpret_cast<const int8_t*>(su), reinterpret_cast<int*>(xq), reinterpret_cast<float*>(xs), T);
  if (err) return err;
  auto rp = reinterpret_cast<const float*>(router);
  auto bp = reinterpret_cast<const float*>(bias);
  auto pp = reinterpret_cast<float*>(tmp_probs);
  auto sp = reinterpret_cast<float*>(tmp_sel);
  auto dn = reinterpret_cast<int*>(done);
  auto ip = reinterpret_cast<int*>(out_ids);
  auto wp = reinterpret_cast<float*>(out_w);
#define ROUTER_RDNA_LAUNCH(MT) launch_router_rdna<MT>(stream, hf, rp, bp, pp, sp, dn, ip, wp, w_scale, T)
  if (T <= 1) return ROUTER_RDNA_LAUNCH(1);
  if (T <= 4) return ROUTER_RDNA_LAUNCH(4);
  if (T <= 8) return ROUTER_RDNA_LAUNCH(8);
  if (T <= 16) return ROUTER_RDNA_LAUNCH(16);
  return ROUTER_RDNA_LAUNCH(32);
#undef ROUTER_RDNA_LAUNCH
}

}  // namespace

// inkling_rms_pair_route_rdna, the gate_up experts' input preparation (itq_prep_rows_fast at block 256 on h_16:
// post input scale pis [2304] float32 or none, signs su [2304] int8, xq / xs in the pair-major layout for T rows)
// written by the norm launch itself.
extern "C" int inkling_rms_pair_prep_route_rdna(const void* x, const void* norm_w, int x_stride, float eps,
                                                const void* router, const void* bias, float w_scale,
                                                void* h_f32, void* h_16, void* tmp_probs, void* tmp_sel, void* done,
                                                void* out_ids, void* out_w, int T, const void* pis, const void* su,
                                                void* xq, void* xs, void* stream_pointer) {
  return run_rms_pair_prep_route_rdna<__nv_bfloat16>(x, norm_w, x_stride, eps, router, bias, w_scale, h_f32, h_16,
                                                     tmp_probs, tmp_sel, done, out_ids, out_w, T, pis, su, xq, xs,
                                                     stream_pointer);
}

extern "C" int inkling_rms_pair_prep_route_rdna_f16(const void* x, const void* norm_w, int x_stride, float eps,
                                                    const void* router, const void* bias, float w_scale,
                                                    void* h_f32, void* h_16, void* tmp_probs, void* tmp_sel,
                                                    void* done, void* out_ids, void* out_w, int T, const void* pis,
                                                    const void* su, void* xq, void* xs, void* stream_pointer) {
  return run_rms_pair_prep_route_rdna<__half>(x, norm_w, x_stride, eps, router, bias, w_scale, h_f32, h_16,
                                              tmp_probs, tmp_sel, done, out_ids, out_w, T, pis, su, xq, xs,
                                              stream_pointer);
}

// ============================================================================
// 6. Q8_0 weights x 16-bit activations, float32 sums (no activation quantization): y [M, N] = x [M, K] W^T
// ============================================================================
// For small decode-time projections stored as Q8_0 (Qwen4's hyper-connection linears): half the bytes of a 16-bit
// copy, the file's weights exactly, and the activations as they are.  A Q8_0 block is a half scale d and 32 int8; a
// lane takes whole blocks, sums q_j * x_j for its block in float32 and adds d times that to its total; the lanes of a
// row are then added with the same butterfly.  Wide rows (K >= 2048): one row a workgroup of KS waves, wave w takes
// the block groups w, w + KS, ..., partial sums added in wave order.  Narrow rows (K / 32 = L blocks, L <= 32, a power of
// two): L lanes a row, 32 / L rows a wave, 4 waves a workgroup.  Each of up to 4 vectors gets the same sums in the same
// order as alone.
namespace {

// one Q8_0 block against NV activation rows: the block's quants and scale read once; for every row the 32 products
// summed in order in float32, times the scale, added to that row's total (the same for every NV)
template <typename T16, int NV>
__device__ __forceinline__ void q8_0_block_dots(const uint8_t* __restrict__ blk, const T16* __restrict__ x,
                                                int x_stride, float (&acc)[NV]) {
  int8_t q[32];
  // 34-byte blocks are 2-byte aligned only: the 32 quants after the scale through 16-bit loads
  const uint16_t* hw = reinterpret_cast<const uint16_t*>(blk + 2);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint16_t h = __ldg(hw + i);
    q[2 * i] = int8_t(h & 0xffu);
    q[2 * i + 1] = int8_t(h >> 8);
  }
  const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(blk))));
#pragma unroll
  for (int v = 0; v < NV; ++v) {
    const uint4* xp = reinterpret_cast<const uint4*>(x + size_t(v) * x_stride);
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {   // 4 x 8 16-bit activations
      const uint4 raw = __ldg(xp + c);
      const T16* xv = reinterpret_cast<const T16*>(&raw);
#pragma unroll
      for (int j = 0; j < 8; ++j) s = fmaf(float(q[8 * c + j]), float(xv[j]), s);
    }
    acc[v] += d * s;
  }
}

template <typename T16, int KS, int NV>
__global__ void __launch_bounds__(KS * 32)
q8_0_gemv_wide_rdna_kernel(const uint8_t* __restrict__ w, const T16* __restrict__ x, T16* __restrict__ y, int K,
                           int N, int x_stride, int y_stride, int silu_rows, float hc) {
  __shared__ float part[KS][NV];
  const int row = blockIdx.x, wv = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nb = K >> 5;
  const uint8_t* wr = w + size_t(row) * nb * 34;
  float acc[NV];
#pragma unroll
  for (int v = 0; v < NV; ++v) acc[v] = 0.f;
  for (int b = wv * 32 + lane; b < nb; b += KS * 32) q8_0_block_dots<T16, NV>(wr + size_t(b) * 34, x + b * 32, x_stride, acc);
#pragma unroll
  for (int v = 0; v < NV; ++v) {
    float t = acc[v];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) part[wv][v] = t;
  }
  __syncthreads();
  if (threadIdx.x < NV) {
    const int v = threadIdx.x;
    float sum = part[0][v];
#pragma unroll
    for (int j = 1; j < KS; ++j) sum += part[j][v];
    if (row < silu_rows) {   // the hyper-connections' silu of the low-rank rows: (y / HC) * sigmoid(y / HC) on y as stored
      const float h = float(T16(sum)) / hc;
      sum = h * (1.0f / (1.0f + expf(-h)));
    }
    y[size_t(v) * y_stride + row] = T16(sum);
  }
}

template <typename T16, int L, int NV>
__global__ void __launch_bounds__(128)
q8_0_gemv_narrow_rdna_kernel(const uint8_t* __restrict__ w, const T16* __restrict__ x, T16* __restrict__ y, int N,
                             int x_stride, int y_stride) {
  constexpr int RPW = 32 / L;  // rows a wave
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
  const int row = (blockIdx.x * 4 + wv) * RPW + lane / L, b = lane % L;
  float acc[NV];
#pragma unroll
  for (int v = 0; v < NV; ++v) acc[v] = 0.f;
  if (row < N) q8_0_block_dots<T16, NV>(w + (size_t(row) * L + b) * 34, x + b * 32, x_stride, acc);
#pragma unroll
  for (int v = 0; v < NV; ++v) {
    float t = acc[v];
#pragma unroll
    for (int o = L / 2; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (b == 0 && row < N) y[size_t(v) * y_stride + row] = T16(t);
  }
}

template <typename T16, int NV>
int launch_q8_0_gemv_rdna(const uint8_t* w, const T16* x, T16* y, int K, int N, int x_stride, int y_stride,
                          int silu_rows, float hc, cudaStream_t stream) {
  const int L = K >> 5;
  if (K >= 2048) {
    const int ks = K >= 8192 ? 8 : 4;
    if (ks == 8)
      q8_0_gemv_wide_rdna_kernel<T16, 8, NV><<<N, 256, 0, stream>>>(w, x, y, K, N, x_stride, y_stride, silu_rows, hc);
    else
      q8_0_gemv_wide_rdna_kernel<T16, 4, NV><<<N, 128, 0, stream>>>(w, x, y, K, N, x_stride, y_stride, silu_rows, hc);
    return int(cudaGetLastError());
  }
  if (silu_rows > 0) return int(cudaErrorInvalidValue);   // the silu epilogue: wide rows only
#define Q8_NARROW(LV)                                                                                            \
  q8_0_gemv_narrow_rdna_kernel<T16, LV, NV><<<(N + 4 * (32 / LV) - 1) / (4 * (32 / LV)), 128, 0, stream>>>(      \
      w, x, y, N, x_stride, y_stride)
  switch (L) {
    case 1: Q8_NARROW(1); break;
    case 2: Q8_NARROW(2); break;
    case 4: Q8_NARROW(4); break;
    case 8: Q8_NARROW(8); break;
    case 16: Q8_NARROW(16); break;
    case 32: Q8_NARROW(32); break;
    default: return int(cudaErrorInvalidValue);
  }
#undef Q8_NARROW
  return int(cudaGetLastError());
}

template <typename T16>
int run_q8_0_gemv_rdna(const void* w, const void* x, void* y, int M, int K, int N, int x_stride, int y_stride,
                       int silu_rows, float hc, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (M < 1 || K % 32 || N < 1 || (reinterpret_cast<uintptr_t>(x) & 15) || x_stride % 8) return int(cudaErrorInvalidValue);
  auto wp = reinterpret_cast<const uint8_t*>(w);
  auto xp = reinterpret_cast<const T16*>(x);
  auto yp = reinterpret_cast<T16*>(y);
  for (int m0 = 0; m0 < M; m0 += 4) {
    const int nv = M - m0 < 4 ? M - m0 : 4;
    const T16* xm = xp + size_t(m0) * x_stride;
    T16* ym = yp + size_t(m0) * y_stride;
    int err = 0;
    if (nv == 1) err = launch_q8_0_gemv_rdna<T16, 1>(wp, xm, ym, K, N, x_stride, y_stride, silu_rows, hc, stream);
    else if (nv == 2) err = launch_q8_0_gemv_rdna<T16, 2>(wp, xm, ym, K, N, x_stride, y_stride, silu_rows, hc, stream);
    else if (nv == 3) err = launch_q8_0_gemv_rdna<T16, 3>(wp, xm, ym, K, N, x_stride, y_stride, silu_rows, hc, stream);
    else err = launch_q8_0_gemv_rdna<T16, 4>(wp, xm, ym, K, N, x_stride, y_stride, silu_rows, hc, stream);
    if (err) return err;
  }
  return 0;
}

}  // namespace

// y [M, N] (16-bit, row stride y_stride) = x [M, K] (16-bit, row stride x_stride, 16-byte aligned) W^T, W: Q8_0 rows
// [N, K / 32 * 34] bytes; silu_rows > 0 (K >= 2048 only): rows below it stored as silu(y / hc) of their 16-bit value.
extern "C" int inkling_q8_0_gemv_rdna(const void* w, const void* x, void* y, int M, int K, int N, int x_stride,
                                      int y_stride, int silu_rows, float hc, void* stream_pointer) {
  return run_q8_0_gemv_rdna<__nv_bfloat16>(w, x, y, M, K, N, x_stride, y_stride, silu_rows, hc, stream_pointer);
}

extern "C" int inkling_q8_0_gemv_rdna_f16(const void* w, const void* x, void* y, int M, int K, int N, int x_stride,
                                          int y_stride, int silu_rows, float hc, void* stream_pointer) {
  return run_q8_0_gemv_rdna<__half>(w, x, y, M, K, N, x_stride, y_stride, silu_rows, hc, stream_pointer);
}

// ============================================================================
// 7. The routed experts' combine and the MoE output's static conv + residual in one launch
// ============================================================================
// itq_moe_post_combine_kernel (down's output rotation, signs, post output scale, the weighted sum of the 8 routed rows)
// whose first wave then runs conv_add_2304_kernel's arithmetic on its 8 values a lane: the 4-tap conv state update and
// (x + conv) / sqrt(5) + residual.  Both kernels' operations in their order: the same output and state bits, one launch
// and one float32 round trip fewer.
namespace {

__device__ __forceinline__ float cc_round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float cc_read(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float cc_read(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float cc_read(const float* p) { return *p; }
__device__ __forceinline__ void cc_write(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ void cc_write(__half* p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void cc_write(float* p, float v) { *p = v; }

template <typename StT, bool HasRes>
__global__ void __launch_bounds__(256)
itq_post_combine_conv_rdna_kernel(const float* __restrict__ y, const int8_t* __restrict__ sv,
                                  const float* __restrict__ pos, const int* __restrict__ ids,
                                  const float* __restrict__ weights, const float* __restrict__ W,
                                  StT* __restrict__ ST, int64_t stride_sb, int64_t stride_sc, int64_t stride_sk,
                                  const void* __restrict__ SIDX, int stride_sidx, int sidx_is_i64,
                                  const float* __restrict__ RES, int stride_res, float* __restrict__ OUT,
                                  int offset) {
  __shared__ float sm[8][256];
  const int blk = blockIdx.x;
  const int t = blockIdx.y;
  const int s = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int e0 = blk * 256 + lane * 8;
  const uint2 sv8 = *reinterpret_cast<const uint2*>(sv + e0);
  const int r = t * 8 + s;
  const int e = __ldg(ids + r);
  const float w = __ldg(weights + r);

  float v[8];
  load8_f32(y + size_t(r) * 2304 + e0, v);
  // 256-point Hadamard transform in registers (itq_kernels.cu fwht_regs<1>)
#pragma unroll
  for (int h = 1; h < 8; h <<= 1)
#pragma unroll
    for (int q = 0; q < 8; ++q)
      if ((q & h) == 0) {
        const float a = v[q], c = v[q + h];
        v[q] = a + c;
        v[q + h] = a - c;
      }
#pragma unroll
  for (int mk = 1; mk < 32; mk <<= 1) {
    const bool upper = (lane & mk) != 0;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float o = __shfl_xor_sync(0xffffffffu, v[q], mk);
      v[q] = upper ? o - v[q] : v[q] + o;
    }
  }
  float pos8[8];
  if (pos) load8_f32(pos + size_t(e) * 2304 + e0, pos8);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float val = cc_round_bf16(v[i] * 0.0625f * float(int8_t(((i < 4 ? sv8.x : sv8.y) >> (8 * (i & 3))) & 0xffu)));
    if (pos) val *= pos8[i];
    sm[s][lane * 8 + i] = val * w;
  }
  __syncthreads();
  if (s != 0) return;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = sm[0][lane * 8 + i];
#pragma unroll
  for (int k = 1; k < 8; ++k) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += sm[k][lane * 8 + i];
  }
  // conv_add_2304_kernel on these 8 channels
  const int64_t sidx = sidx_is_i64
      ? reinterpret_cast<const int64_t*>(SIDX)[int64_t(t) * stride_sidx]
      : int64_t(reinterpret_cast<const int32_t*>(SIDX)[int64_t(t) * stride_sidx]);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c = e0 + i;
    const float x = acc[i];
    const float4 wc = *reinterpret_cast<const float4*>(W + c * 4);
    StT* stp = ST + sidx * stride_sb + int64_t(offset + c) * stride_sc;
    const float h2 = cc_read(stp + 2 * stride_sk);
    const float h1 = cc_read(stp + 1 * stride_sk);
    const float h0 = cc_read(stp + 0 * stride_sk);
    float a = x * wc.w;
    a = fmaf(h2, wc.z, a);
    a = fmaf(h1, wc.y, a);
    a = fmaf(h0, wc.x, a);
    cc_write(stp + 2 * stride_sk, x);
    cc_write(stp + 1 * stride_sk, h2);
    cc_write(stp + 0 * stride_sk, h1);
    float out = (x + a) * 0.44721359549995793928f;
    if constexpr (HasRes) {   // as conv_add_2304_kernel: the same contraction of the scale and the residual add
      out += RES[int64_t(t) * stride_res + c];
    }
    OUT[int64_t(t) * 2304 + c] = out;
  }
}

}  // namespace

// itq_moe_post_combine followed by inkling_conv_add_2304 (float32 input) in one launch.  st_code: the conv state's
// dtype (1 BF16, 2 FP16, 0 float32); res may be null.
extern "C" int inkling_itq_post_combine_conv_rdna(const void* y, const void* sv, const void* pos, const void* ids,
                                                  const void* weights, const void* w_conv, void* st, int st_code,
                                                  long long stride_sb, long long stride_sc, long long stride_sk,
                                                  const void* sidx, int stride_sidx, int sidx_is_i64,
                                                  const void* res, int stride_res, void* out, int offset, int T,
                                                  void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || sidx == nullptr || st == nullptr) return int(cudaErrorInvalidValue);
#define PCC_LAUNCH(STT)                                                                                            \
  if (res) PCC_LAUNCH2(STT, true) else PCC_LAUNCH2(STT, false)
#define PCC_LAUNCH2(STT, HR)                                                                                       \
  itq_post_combine_conv_rdna_kernel<STT, HR><<<dim3(9, T), dim3(256), 0, stream>>>(                                 \
      reinterpret_cast<const float*>(y), reinterpret_cast<const int8_t*>(sv), reinterpret_cast<const float*>(pos),  \
      reinterpret_cast<const int*>(ids), reinterpret_cast<const float*>(weights),                                  \
      reinterpret_cast<const float*>(w_conv), reinterpret_cast<STT*>(st), stride_sb, stride_sc, stride_sk, sidx,   \
      stride_sidx, sidx_is_i64, reinterpret_cast<const float*>(res), stride_res, reinterpret_cast<float*>(out),    \
      offset);
  if (st_code == 1) {
    PCC_LAUNCH(__nv_bfloat16)
  } else if (st_code == 2) {
    PCC_LAUNCH(__half)
  } else {
    PCC_LAUNCH(float)
  }
#undef PCC_LAUNCH2
#undef PCC_LAUNCH
  return int(cudaGetLastError());
}

// ============================================================================
// 8. Softmax top-8 of 256 router logits (Qwen4's MoE router) in one workgroup a token
// ============================================================================
// 256 threads, one an expert: the row's max and sum of exp(x - max) over the workgroup (wave butterflies, then the 8
// wave results in order), probability = exp(x - max) / sum as a product with the reciprocal; each thread's rank among
// the 256 probabilities (higher first, a tie to the smaller expert) is its place in an argmax-by-rounds selection, so
// the 8 ranked first are the top 8 in that order; optionally renormalized to sum to 1.  Replaces a generic top-k
// softmax kernel with a single pass; the probabilities can differ from it in their last bit (another summation
// order of the exponentials).
namespace {

template <typename T>
__global__ void __launch_bounds__(256)
topk8_softmax_256_rdna_kernel(const T* __restrict__ logits, int stride, int* __restrict__ out_ids,
                              float* __restrict__ out_w, int renormalize) {
  __shared__ float sm_red[8];
  __shared__ float sm_p[256];
  __shared__ float sm_top_p[8];
  __shared__ int sm_top_id[8];
  const int t = blockIdx.x, e = threadIdx.x, lane = e & 31, wv = e >> 5;
  const float x = float(logits[size_t(t) * stride + e]);
  float m = x;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) sm_red[wv] = m;
  __syncthreads();
  float mx = sm_red[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) mx = fmaxf(mx, sm_red[i]);
  __syncthreads();
  const float ex = expf(x - mx);
  float s = ex;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) sm_red[wv] = s;
  __syncthreads();
  float sum = sm_red[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) sum += sm_red[i];
  const float p = ex * (1.0f / sum);
  sm_p[e] = p;
  __syncthreads();
  int rank = 0;
#pragma unroll 8
  for (int j = 0; j < 256; ++j) {
    const float o = sm_p[j];
    rank += (o > p || (o == p && j < e)) ? 1 : 0;
  }
  if (rank < 8) {
    sm_top_id[rank] = e;
    sm_top_p[rank] = p;
  }
  __syncthreads();
  if (e == 0) {
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) tot += sm_top_p[k];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      out_ids[t * 8 + k] = sm_top_id[k];
      out_w[t * 8 + k] = renormalize ? sm_top_p[k] / tot : sm_top_p[k];
    }
  }
}

}  // namespace

// ids int32 [T, 8], weights float32 [T, 8] from logits [T, 256] (row stride in elements); dtype 1 BF16, 2 FP16, 0 float32
extern "C" int inkling_topk8_softmax_256_rdna(const void* logits, int dtype, int stride, int T, void* out_ids,
                                              void* out_w, int renormalize, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
  auto ip = reinterpret_cast<int*>(out_ids);
  auto wp = reinterpret_cast<float*>(out_w);
  if (dtype == 1)
    topk8_softmax_256_rdna_kernel<__nv_bfloat16><<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits), stride, ip, wp, renormalize);
  else if (dtype == 2)
    topk8_softmax_256_rdna_kernel<__half><<<T, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(logits), stride, ip, wp, renormalize);
  else
    topk8_softmax_256_rdna_kernel<float><<<T, 256, 0, stream>>>(
        reinterpret_cast<const float*>(logits), stride, ip, wp, renormalize);
  return int(cudaGetLastError());
}

// ============================================================================
// 9. Qwen4's MoE output: routed experts + sigmoid-gated shared expert in one launch
// ============================================================================
// out = bf16(bf16(routed) + bf16(bf16(sigmoid(gate)) * shared)): the routed experts' float32 output rounded as its
// .to(bfloat16), the shared expert's gate as torch.sigmoid on BF16, the product and the sum as BF16 tensor ops, in
// that order.  Replaces 4 elementwise launches a layer (the copy, the sigmoid, the broadcast product, the add).
namespace {

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__global__ void __launch_bounds__(256)
moe_shexp_epilogue_rdna_kernel(const float* __restrict__ routed, const __nv_bfloat16* __restrict__ gate,
                               int gate_stride, const __nv_bfloat16* __restrict__ shared, int shared_stride,
                               __nv_bfloat16* __restrict__ out, int D) {
  const int t = blockIdx.x;
  const float g = __bfloat162float(gate[size_t(t) * gate_stride]);
  const float s = bf16r(1.0f / (1.0f + expf(-g)));
  for (int i = threadIdx.x; i < D; i += 256) {
    const float r = bf16r(routed[size_t(t) * D + i]);
    const float m = bf16r(s * __bfloat162float(shared[size_t(t) * shared_stride + i]));
    out[size_t(t) * D + i] = __float2bfloat16_rn(r + m);
  }
}

}  // namespace

extern "C" int inkling_moe_shexp_epilogue_rdna(const void* routed, const void* gate, int gate_stride,
                                               const void* shared, int shared_stride, void* out, int T, int D,
                                               void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || D < 1) return int(cudaErrorInvalidValue);
  moe_shexp_epilogue_rdna_kernel<<<T, 256, 0, stream>>>(
      reinterpret_cast<const float*>(routed), reinterpret_cast<const __nv_bfloat16*>(gate), gate_stride,
      reinterpret_cast<const __nv_bfloat16*>(shared), shared_stride, reinterpret_cast<__nv_bfloat16*>(out), D);
  return int(cudaGetLastError());
}

// ============================================================================
// 10. Qwen4's MoE router at decode sizes: a 2048-wide 16-bit GEMV and the softmax top-8 of 256 in one wave a token
// ============================================================================
// (a) y [T, N] (16-bit, row stride y_stride) = x [T, 2048] W^T for W [N, 2048] in the same 16-bit type (the router's
//     256 rows, and the shared expert's gate row stacked below them): one workgroup a (row, token), 8 values a
//     thread, float32 products and sums, rounded once.
// (b) the softmax over 256 logits and its 8 largest probabilities, highest first (the lower index first among equal
//     ones), a wave a token with 8 logits a lane: the 8 picks are wave reductions on the logits themselves (the
//     softmax keeps their order), with no shared memory and no barrier, and renormalized weights take the 8 winners'
//     exponentials only (a wave runs its instructions one after the other: 256 exponentials were most of its time).
//     The weights can differ from topk8_softmax_256_rdna_kernel's in their last bits.
namespace {

template <typename T16>
__global__ void __launch_bounds__(256)
gemv_16_2048_rdna_kernel(const T16* __restrict__ x, int x_stride, const T16* __restrict__ w,
                         T16* __restrict__ y, int y_stride) {
  __shared__ float sm[8];
  const int n = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  float a[2][4], b[2][4];
  const T16* xp = x + size_t(t) * x_stride + tid * 8;
  const T16* wp = w + size_t(n) * 2048 + tid * 8;
  load4_16(xp, a[0]);
  load4_16(xp + 4, a[1]);
  load4_16(wp, b[0]);
  load4_16(wp + 4, b[1]);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s = fmaf(a[i >> 2][i & 3], b[i >> 2][i & 3], s);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((tid & 31) == 0) sm[tid >> 5] = s;
  __syncthreads();
  if (tid == 0) {
    const float sum = ((sm[0] + sm[1]) + (sm[2] + sm[3])) + ((sm[4] + sm[5]) + (sm[6] + sm[7]));
    if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
      y[size_t(t) * y_stride + n] = __float2bfloat16_rn(sum);
    } else {
      y[size_t(t) * y_stride + n] = __float2half_rn(sum);
    }
  }
}

template <typename T>
__device__ __forceinline__ float topk_logit(const T* p) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __bfloat162float(*p);
  } else if constexpr (std::is_same_v<T, __half>) {
    return __half2float(*p);
  } else {
    return *p;
  }
}

template <typename T>
__global__ void __launch_bounds__(32)
topk8_softmax_256_wave_rdna_kernel(const T* __restrict__ logits, int stride, int* __restrict__ out_ids,
                                   float* __restrict__ out_w, int renormalize) {
  const int t = blockIdx.x, lane = threadIdx.x;
  const T* row = logits + size_t(t) * stride + lane * 8;
  float x[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] = topk_logit(row + i);
  // the 8 largest logits (the softmax keeps their order), highest first, the lower index first among equal ones
  float top_x[8];
  int top_i[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = x[0];
    int bi = lane * 8;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
      if (x[i] > bv) {
        bv = x[i];
        bi = lane * 8 + i;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    top_x[k] = bv;
    top_i[k] = bi;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (bi == lane * 8 + i) x[i] = -3.0e38f;
    }
  }
  // renormalized weights need the 8 winners' exponentials only (the sum over all 256 cancels); else that sum too
  float sum_rest = 0.0f;
  if (!renormalize) {
#pragma unroll
    for (int i = 0; i < 8; ++i) sum_rest += (x[i] > -2.0e38f) ? expf(x[i] - top_x[0]) : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_rest += __shfl_xor_sync(0xffffffffu, sum_rest, o);
  }
  if (lane == 0) {
    float ex[8];
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ex[k] = expf(top_x[k] - top_x[0]);
      tot += ex[k];
    }
    const float den = renormalize ? tot : tot + sum_rest;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      out_ids[t * 8 + k] = top_i[k];
      out_w[t * 8 + k] = ex[k] / den;
    }
  }
}

}  // namespace

// x [T, 2048], w [N, 2048], y [T, N] (row stride y_stride): 16-bit, f16 = 0 BF16, 1 FP16
extern "C" int inkling_gemv_16_2048_rdna(const void* x, int x_stride, const void* w, void* y, int y_stride, int T,
                                         int N, int f16, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || N < 1) return int(cudaErrorInvalidValue);
  if (f16)
    gemv_16_2048_rdna_kernel<__half><<<dim3(N, T), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x), x_stride, reinterpret_cast<const __half*>(w),
        reinterpret_cast<__half*>(y), y_stride);
  else
    gemv_16_2048_rdna_kernel<__nv_bfloat16><<<dim3(N, T), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), x_stride, reinterpret_cast<const __nv_bfloat16*>(w),
        reinterpret_cast<__nv_bfloat16*>(y), y_stride);
  return int(cudaGetLastError());
}

// inkling_topk8_softmax_256_rdna's arguments and result, a wave a token
extern "C" int inkling_topk8_softmax_256_wave_rdna(const void* logits, int dtype, int stride, int T, void* out_ids,
                                                   void* out_w, int renormalize, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
  auto ip = reinterpret_cast<int*>(out_ids);
  auto wp = reinterpret_cast<float*>(out_w);
  if (dtype == 1)
    topk8_softmax_256_wave_rdna_kernel<__nv_bfloat16><<<T, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits), stride, ip, wp, renormalize);
  else if (dtype == 2)
    topk8_softmax_256_wave_rdna_kernel<__half><<<T, 32, 0, stream>>>(
        reinterpret_cast<const __half*>(logits), stride, ip, wp, renormalize);
  else
    topk8_softmax_256_wave_rdna_kernel<float><<<T, 32, 0, stream>>>(
        reinterpret_cast<const float*>(logits), stride, ip, wp, renormalize);
  return int(cudaGetLastError());
}

// ============================================================================
// 11. Qwen4's hyper-connection: the gate GEMV (Q8_0 [HC * HD, 256]) and the gated mix of the streams in one launch
// ============================================================================
// gate [HC * HD] = W lowrank (q8_0_gemv_narrow_rdna_kernel's sums, rounded to 16 bits as its output is), then
// out [d] = (sum over the HC = 4 streams s, in order, of sigmoid(gate [s HD + d]) * xn [s HD + d]) / 4: a wave holds one
// d, its 4 groups of 8 lanes the 4 streams (a lane a Q8_0 block of the row).  Replaces the GEMV's launch and the
// mix's, and the 8192-wide gate between them.
namespace {

template <typename T16>
__global__ void __launch_bounds__(128)
q8_0_up_gate_mix_rdna_kernel(const uint8_t* __restrict__ w, const T16* __restrict__ x, int x_stride,
                             const T16* __restrict__ xn, int xn_stride, T16* __restrict__ out, int out_stride,
                             int HD) {
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5, m = blockIdx.y;
  const int d = blockIdx.x * 4 + wv, s = lane >> 3, b = lane & 7;
  const int row = s * HD + d;
  float acc[1] = {0.f};
  if (d < HD) q8_0_block_dots<T16, 1>(w + (size_t(row) * 8 + b) * 34, x + size_t(m) * x_stride + b * 32, x_stride, acc);
  float t = acc[0];
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
  float term = 0.f;
  if (b == 0 && d < HD) {
    const float g = float(T16(t));
    term = (1.0f / (1.0f + expf(-g))) * float(xn[size_t(m) * xn_stride + row]);
  }
  const float t1 = __shfl_xor_sync(0xffffffffu, term, 8);
  const float t2 = __shfl_xor_sync(0xffffffffu, term, 16);
  const float t3 = __shfl_xor_sync(0xffffffffu, term, 24);
  if (lane == 0 && d < HD) out[size_t(m) * out_stride + d] = T16((((term + t1) + t2) + t3) / 4.0f);
}

}  // namespace

// w: Q8_0 rows [4 HD, 256 / 32 * 34]; x [M, 256] (16-bit, 16-byte aligned rows); xn [M, 4 HD]; out [M, HD]; f16 0 / 1
extern "C" int inkling_q8_0_up_gate_mix_rdna(const void* w, const void* x, int x_stride, const void* xn,
                                             int xn_stride, void* out, int out_stride, int M, int HD, int f16,
                                             void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (M < 1 || HD < 4 || HD % 4 || (reinterpret_cast<uintptr_t>(x) & 15) || (M > 1 && x_stride % 8))
    return int(cudaErrorInvalidValue);
  auto wp = reinterpret_cast<const uint8_t*>(w);
  if (f16)
    q8_0_up_gate_mix_rdna_kernel<__half><<<dim3(HD / 4, M), 128, 0, stream>>>(
        wp, reinterpret_cast<const __half*>(x), x_stride, reinterpret_cast<const __half*>(xn), xn_stride,
        reinterpret_cast<__half*>(out), out_stride, HD);
  else
    q8_0_up_gate_mix_rdna_kernel<__nv_bfloat16><<<dim3(HD / 4, M), 128, 0, stream>>>(
        wp, reinterpret_cast<const __nv_bfloat16*>(x), x_stride, reinterpret_cast<const __nv_bfloat16*>(xn),
        xn_stride, reinterpret_cast<__nv_bfloat16*>(out), out_stride, HD);
  return int(cudaGetLastError());
}

// ============================================================================
// 12. Qwen4's hyper-connection linears kept as 16-bit weights (any GGUF format the file stores them in)
// ============================================================================
// The same three launches as the Q8_0 ones above, on the loader's dequantized 16-bit weights (the values vLLM's own
// linear multiplies): (a) the down GEMV, K a multiple of 2048 (gemv_16_2048_rdna_kernel's layout, a thread walking its
// 8 values of every 2048-wide pass), with the hyper-connection silu on the first silu_rows outputs; (b) the up GEMV,
// K = 256, a wave a row; (c) the up GEMV with the streams' gated mix (q8_0_up_gate_mix_rdna_kernel's mix).
namespace {

template <typename T16>
__device__ __forceinline__ float dot8_16(const T16* __restrict__ a, const T16* __restrict__ b, float s) {
  float av[2][4], bv[2][4];
  load4_16(a, av[0]);
  load4_16(a + 4, av[1]);
  load4_16(b, bv[0]);
  load4_16(b + 4, bv[1]);
#pragma unroll
  for (int i = 0; i < 8; ++i) s = fmaf(av[i >> 2][i & 3], bv[i >> 2][i & 3], s);
  return s;
}

template <typename T16>
__global__ void __launch_bounds__(256)
gemv_16_wide_rdna_kernel(const T16* __restrict__ x, int x_stride, const T16* __restrict__ w,
                         T16* __restrict__ y, int y_stride, int K, int silu_rows, float hc) {
  __shared__ float sm[8];
  const int n = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const T16* xp = x + size_t(t) * x_stride + tid * 8;
  const T16* wp = w + size_t(n) * K + tid * 8;
  float s = 0.0f;
  for (int k0 = 0; k0 < K; k0 += 2048) s = dot8_16(xp + k0, wp + k0, s);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((tid & 31) == 0) sm[tid >> 5] = s;
  __syncthreads();
  if (tid == 0) {
    float sum = ((sm[0] + sm[1]) + (sm[2] + sm[3])) + ((sm[4] + sm[5]) + (sm[6] + sm[7]));
    if (n < silu_rows) {   // (y / HC) * sigmoid(y / HC) on y as stored, as q8_0_gemv_wide_rdna_kernel
      const float h = float(T16(sum)) / hc;
      sum = h * (1.0f / (1.0f + expf(-h)));
    }
    y[size_t(t) * y_stride + n] = T16(sum);
  }
}

// K = 256: 4 rows a workgroup, a wave a row.  MIX: the rows are the 4 streams of one output d (row s HD + d), and the
// workgroup's 4 waves 4 outputs; out [d] = (sum over s, in order, of sigmoid(gate) * xn [s HD + d]) / 4.
template <typename T16, bool MIX>
__global__ void __launch_bounds__(128)
gemv_16_256_rdna_kernel(const T16* __restrict__ x, int x_stride, const T16* __restrict__ w, T16* __restrict__ y,
                        int y_stride, int N, const T16* __restrict__ xn, int xn_stride) {
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5, t = blockIdx.y;
  const T16* xp = x + size_t(t) * x_stride + lane * 8;
  if constexpr (!MIX) {
    const int row = blockIdx.x * 4 + wv;
    if (row >= N) return;
    float s = dot8_16(xp, w + size_t(row) * 256 + lane * 8, 0.0f);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) y[size_t(t) * y_stride + row] = T16(s);
  } else {
    const int HD = N >> 2;
    const int d = blockIdx.x * 4 + wv;   // the wave's output; its 4 streams one after another
    float term[4];
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int row = st * HD + d;
      float s = (d < HD) ? dot8_16(xp, w + size_t(row) * 256 + lane * 8, 0.0f) : 0.0f;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      const float g = float(T16(s));
      term[st] = (lane == 0 && d < HD) ? (1.0f / (1.0f + expf(-g))) * float(xn[size_t(t) * xn_stride + row]) : 0.0f;
    }
    if (lane == 0 && d < HD) y[size_t(t) * y_stride + d] = T16((((term[0] + term[1]) + term[2]) + term[3]) / 4.0f);
  }
}

}  // namespace

// y [T, N] = x [T, K] W^T, W [N, K] and x in one 16-bit type (f16 0 BF16 / 1 FP16); K a multiple of 2048 (silu_rows:
// the first outputs stored as silu(y / hc) of their 16-bit value) or K = 256.  x rows 8-byte aligned.
extern "C" int inkling_gemv_16_rdna(const void* x, int x_stride, const void* w, void* y, int y_stride, int T, int N,
                                    int K, int silu_rows, float hc, int f16, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || N < 1 || (reinterpret_cast<uintptr_t>(x) & 7) || x_stride % 4) return int(cudaErrorInvalidValue);
#define GEMV16(T16)                                                                                              \
  do {                                                                                                           \
    auto xp = reinterpret_cast<const T16*>(x);                                                                   \
    auto wp = reinterpret_cast<const T16*>(w);                                                                   \
    auto yp = reinterpret_cast<T16*>(y);                                                                         \
    if (K == 256 && silu_rows == 0)                                                                              \
      gemv_16_256_rdna_kernel<T16, false><<<dim3((N + 3) / 4, T), 128, 0, stream>>>(xp, x_stride, wp, yp,       \
                                                                                     y_stride, N, nullptr, 0);  \
    else if (K >= 2048 && K % 2048 == 0)                                                                         \
      gemv_16_wide_rdna_kernel<T16><<<dim3(N, T), 256, 0, stream>>>(xp, x_stride, wp, yp, y_stride, K,           \
                                                                    silu_rows, hc);                              \
    else                                                                                                         \
      return int(cudaErrorInvalidValue);                                                                         \
  } while (0)
  if (f16) GEMV16(__half);
  else GEMV16(__nv_bfloat16);
#undef GEMV16
  return int(cudaGetLastError());
}

// out [T, N / 4] from x [T, 256], W [N, 256] (the 4 streams' rows s N / 4 + d) and xn [T, N]: the up GEMV and the mix
extern "C" int inkling_gemv_16_up_gate_mix_rdna(const void* x, int x_stride, const void* w, const void* xn,
                                                int xn_stride, void* out, int out_stride, int T, int N, int f16,
                                                void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || N < 16 || N % 16 || (reinterpret_cast<uintptr_t>(x) & 7) || x_stride % 4)
    return int(cudaErrorInvalidValue);
  if (f16)
    gemv_16_256_rdna_kernel<__half, true><<<dim3(N / 16, T), 128, 0, stream>>>(
        reinterpret_cast<const __half*>(x), x_stride, reinterpret_cast<const __half*>(w),
        reinterpret_cast<__half*>(out), out_stride, N, reinterpret_cast<const __half*>(xn), xn_stride);
  else
    gemv_16_256_rdna_kernel<__nv_bfloat16, true><<<dim3(N / 16, T), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), x_stride, reinterpret_cast<const __nv_bfloat16*>(w),
        reinterpret_cast<__nv_bfloat16*>(out), out_stride, N, reinterpret_cast<const __nv_bfloat16*>(xn),
        xn_stride);
  return int(cudaGetLastError());
}

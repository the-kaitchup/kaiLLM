// SPDX-License-Identifier: Apache-2.0
// Inkling decode-fused kernels for AMD RDNA 3 GPUs (ROCm, gfx11).  This translation unit includes
// inkling_decode_fused.cu unchanged (its kernels are exported from this library as well) and adds:
//   1. inkling_attn_rms_2304_q8_1_rdna[_f16]: attn_rms_2304_kernel with fused ggml q8_1 quantization directly
//      from the rounded 16-bit outputs in registers (4 consecutive lanes x 8 elements = 1 QK8_1 block of 32),
//      matching ggml_quantize_q8_1 bit for bit (exact mask 16, 8, 4, 2, 1 sum tree via wave-local shared memory).
//   2. inkling_mix_rdna_2304: single-launch depth mix for D=2304, 1<=S<=8, 1<=NQ<=4, any T>=1.  Avoids the 2-launch
//      global inv_rms/scores roundtrip of mix_2pass (no PDL on ROCm) and the 2*S+1 barriers of mix_fused_2304_kernel:
//      reads every state once into registers, uses 2 workgroup barriers total, and matches mix_2pass bit for bit.
#include "inkling_decode_fused.cu"

#if !defined(__HIP_PLATFORM_AMD__)
#error "inkling_decode_fused_rdna.cu is built with hipcc for AMD GPUs only"
#endif

namespace {

__device__ __forceinline__ uint32_t pack4_q8_1_rdna(float a, float b, float c, float e, float d) {
  const uint32_t q0 = uint32_t(uint8_t(static_cast<int8_t>(roundf(a / d))));
  const uint32_t q1 = uint32_t(uint8_t(static_cast<int8_t>(roundf(b / d))));
  const uint32_t q2 = uint32_t(uint8_t(static_cast<int8_t>(roundf(c / d))));
  const uint32_t q3 = uint32_t(uint8_t(static_cast<int8_t>(roundf(e / d))));
  return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

// Grid: (T, N_IN), Block: 288 (9 warps, 8 dims/thread = 2304; 72 QK8_1 blocks + 8 zero-padded blocks -> 720 int32/row)
template <typename OutT, int N_IN>
__global__ void __launch_bounds__(288)
attn_rms_2304_q8_1_rdna_kernel(
    const float* __restrict__ x0, const float* __restrict__ x1, const float* __restrict__ x2,
    int st0, int st1, int st2,
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,
    OutT* __restrict__ o0, OutT* __restrict__ o1, OutT* __restrict__ o2,
    int32_t* __restrict__ q0, int32_t* __restrict__ q1, int32_t* __restrict__ q2,
    float eps) {
  __shared__ float sm[9];
  __shared__ float4 sm_q[72][3][2];  // 6.75 KB: grp 1..3 store 2 float4s each for exact mask 16,8,4,2,1 block sum
  const int t = blockIdx.x;
  const int j = blockIdx.y;
  const int tid = threadIdx.x;  // 0..287
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = tid * 8;

  const float* xp = (j == 0) ? x0 : (j == 1 ? x1 : x2);
  const int st = (j == 0) ? st0 : (j == 1 ? st1 : st2);
  const float* wp = (j == 0) ? w0 : (j == 1 ? w1 : w2);
  OutT* op = (j == 0) ? o0 : (j == 1 ? o1 : o2);
  int32_t* qp = (j == 0) ? q0 : (j == 1 ? q1 : q2);

  const float4 xa = *reinterpret_cast<const float4*>(xp + int64_t(t) * st + d0);
  const float4 xb = *reinterpret_cast<const float4*>(xp + int64_t(t) * st + d0 + 4);
  const float4 wa = *reinterpret_cast<const float4*>(wp + d0);
  const float4 wb = *reinterpret_cast<const float4*>(wp + d0 + 4);

  float ss = xa.x * xa.x + xa.y * xa.y + xa.z * xa.z + xa.w * xa.w
           + xb.x * xb.x + xb.y * xb.y + xb.z * xb.z + xb.w * xb.w;
  ss = warp_sum32(ss);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int ww = 0; ww < 9; ++ww) tot += sm[ww];
  const float inv = rsqrtf(tot * (1.0f / 2304.0f) + eps);

  float qv[8];
  if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
    __nv_bfloat162 ob[4];
    ob[0] = __floats2bfloat162_rn(xa.x * inv * wa.x, xa.y * inv * wa.y);
    ob[1] = __floats2bfloat162_rn(xa.z * inv * wa.z, xa.w * inv * wa.w);
    ob[2] = __floats2bfloat162_rn(xb.x * inv * wb.x, xb.y * inv * wb.y);
    ob[3] = __floats2bfloat162_rn(xb.z * inv * wb.z, xb.w * inv * wb.w);
    *reinterpret_cast<uint4*>(op + int64_t(t) * 2304 + d0) = *reinterpret_cast<const uint4*>(ob);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(ob[i]);
      qv[2 * i] = f.x;
      qv[2 * i + 1] = f.y;
    }
  } else {
    __half2 ob[4];
    ob[0] = __floats2half2_rn(xa.x * inv * wa.x, xa.y * inv * wa.y);
    ob[1] = __floats2half2_rn(xa.z * inv * wa.z, xa.w * inv * wa.w);
    ob[2] = __floats2half2_rn(xb.x * inv * wb.x, xb.y * inv * wb.y);
    ob[3] = __floats2half2_rn(xb.z * inv * wb.z, xb.w * inv * wb.w);
    *reinterpret_cast<uint4*>(op + int64_t(t) * 2304 + d0) = *reinterpret_cast<const uint4*>(ob);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(ob[i]);
      qv[2 * i] = f.x;
      qv[2 * i + 1] = f.y;
    }
  }

  if (qp == nullptr) return;
  const int ib = tid >> 2;   // 0..71
  const int grp = tid & 3;   // 0..3 (4 consecutive lanes in one wave = 32 elems)

  // amax is associative/commutative: 2 lane exchanges per thread
  float amax = fmaxf(
      fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
      fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

  // Exact quantize_q8_1 sum tree (masks 16, 8, 4, 2, 1) with zero extra shuffles via wave-local LDS
  if (grp > 0) {
    sm_q[ib][grp - 1][0] = make_float4(qv[0], qv[1], qv[2], qv[3]);
    sm_q[ib][grp - 1][1] = make_float4(qv[4], qv[5], qv[6], qv[7]);
  }
  __syncwarp();

  const float d = amax / 127.0f;
  uint32_t p0 = 0u, p1 = 0u;
  if (amax != 0.0f) {
    p0 = pack4_q8_1_rdna(qv[0], qv[1], qv[2], qv[3], d);
    p1 = pack4_q8_1_rdna(qv[4], qv[5], qv[6], qv[7], d);
  }
  int32_t* qrow = qp + int64_t(t) * 720;  // kx_padded = 2560 -> 80 blocks x 9 int32s
  int32_t* blk = qrow + ib * 9;
  blk[1 + 2 * grp] = int32_t(p0);
  blk[2 + 2 * grp] = int32_t(p1);
  if (grp == 0) {
    const float4 g1a = sm_q[ib][0][0], g1b = sm_q[ib][0][1];
    const float4 g2a = sm_q[ib][1][0], g2b = sm_q[ib][1][1];
    const float4 g3a = sm_q[ib][2][0], g3b = sm_q[ib][2][1];
    const float s0 = (qv[0] + g2a.x) + (g1a.x + g3a.x);
    const float s1 = (qv[1] + g2a.y) + (g1a.y + g3a.y);
    const float s2 = (qv[2] + g2a.z) + (g1a.z + g3a.z);
    const float s3 = (qv[3] + g2a.w) + (g1a.w + g3a.w);
    const float s4 = (qv[4] + g2b.x) + (g1b.x + g3b.x);
    const float s5 = (qv[5] + g2b.y) + (g1b.y + g3b.y);
    const float s6 = (qv[6] + g2b.z) + (g1b.z + g3b.z);
    const float s7 = (qv[7] + g2b.w) + (g1b.w + g3b.w);
    const float sum = ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7));
    __half ds_h[2] = {__float2half(d), __float2half(sum)};
    int32_t ds_bits;
    __builtin_memcpy(&ds_bits, ds_h, sizeof(ds_bits));
    blk[0] = ds_bits;
  }
  if (tid < 72) {
    qrow[72 * 9 + tid] = 0;  // zero the 8 trailing padding blocks (2304..2559)
  }
}

template <typename OutT>
int run_attn_rms_2304_q8_1_rdna(
    int n_in,
    const void* x0, const void* x1, const void* x2, int st0, int st1, int st2,
    const void* w0, const void* w1, const void* w2,
    void* o0, void* o1, void* o2,
    void* q0, void* q1, void* q2,
    float eps, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || (n_in != 1 && n_in != 3)) return int(cudaErrorInvalidValue);
  if (n_in == 1) {
    attn_rms_2304_q8_1_rdna_kernel<OutT, 1><<<dim3(T, 1), dim3(288), 0, stream>>>(
        reinterpret_cast<const float*>(x0), nullptr, nullptr, st0, 0, 0,
        reinterpret_cast<const float*>(w0), nullptr, nullptr,
        reinterpret_cast<OutT*>(o0), nullptr, nullptr,
        reinterpret_cast<int32_t*>(q0), nullptr, nullptr, eps);
    return int(cudaGetLastError());
  }
  attn_rms_2304_q8_1_rdna_kernel<OutT, 3><<<dim3(T, 3), dim3(288), 0, stream>>>(
      reinterpret_cast<const float*>(x0), reinterpret_cast<const float*>(x1), reinterpret_cast<const float*>(x2),
      st0, st1, st2,
      reinterpret_cast<const float*>(w0), reinterpret_cast<const float*>(w1), reinterpret_cast<const float*>(w2),
      reinterpret_cast<OutT*>(o0), reinterpret_cast<OutT*>(o1), reinterpret_cast<OutT*>(o2),
      reinterpret_cast<int32_t*>(q0), reinterpret_cast<int32_t*>(q1), reinterpret_cast<int32_t*>(q2), eps);
  return int(cudaGetLastError());
}

}  // namespace

extern "C" int inkling_attn_rms_2304_q8_1_rdna(
    int n_in,
    const void* x0, const void* x1, const void* x2, int st0, int st1, int st2,
    const void* w0, const void* w1, const void* w2,
    void* o0, void* o1, void* o2,
    void* q0, void* q1, void* q2,
    float eps, int T, void* stream_pointer) {
  return run_attn_rms_2304_q8_1_rdna<__nv_bfloat16>(
      n_in, x0, x1, x2, st0, st1, st2, w0, w1, w2, o0, o1, o2, q0, q1, q2, eps, T, stream_pointer);
}

extern "C" int inkling_attn_rms_2304_q8_1_rdna_f16(
    int n_in,
    const void* x0, const void* x1, const void* x2, int st0, int st1, int st2,
    const void* w0, const void* w1, const void* w2,
    void* o0, void* o1, void* o2,
    void* q0, void* q1, void* q2,
    float eps, int T, void* stream_pointer) {
  return run_attn_rms_2304_q8_1_rdna<__half>(
      n_in, x0, x1, x2, st0, st1, st2, w0, w1, w2, o0, o1, o2, q0, q1, q2, eps, T, stream_pointer);
}

namespace {

// Single-launch depth mix for D=2304, 1<=S<=MAX_S<=8, 1<=NQ<=4, any T>=1.
// Grid: (T,), Block: 288 (9 waves, 8 dims/thread via float4).
// Preserves the exact per-state sum, rsqrt, score, softmax, and fmaf accumulation order of mix_p1_kernel + mix_p2_kernel.
template <int NQ, int MAX_S>
__global__ void __launch_bounds__(288)
mix_rdna_2304_kernel(MixPtrs sp, int S, const float* __restrict__ Q, float* __restrict__ OUT) {
  __shared__ float sm_ss[MAX_S][9];
  __shared__ float sm_dot[NQ][MAX_S][9];
  __shared__ float sm_inv[MAX_S];
  __shared__ float sm_sc[NQ][MAX_S];
  __shared__ float sm_w[NQ][MAX_S];

  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = tid * 8;

  constexpr bool CACHE_Q = (NQ == 1 || MAX_S <= 4);
  float4 qa_reg[CACHE_Q ? NQ : 1];
  float4 qb_reg[CACHE_Q ? NQ : 1];
  if constexpr (CACHE_Q) {
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      qa_reg[q] = *reinterpret_cast<const float4*>(Q + size_t(q) * 2304 + d0);
      qb_reg[q] = *reinterpret_cast<const float4*>(Q + size_t(q) * 2304 + d0 + 4);
    }
  }

  // Every per-state array is indexed only by unrolled compile-time indices (guarded by s < S), so it stays in
  // registers (a runtime-indexed private array goes to scratch memory on AMD), and all states' loads are issued
  // before the first reduction waits on them.  The arithmetic and its order are unchanged.
  float4 xa_s[MAX_S];
  float4 xb_s[MAX_S];
#pragma unroll
  for (int s = 0; s < MAX_S; ++s) {
    if (s < S) {
      const float* xp = sp.p[s] + int64_t(t) * sp.st[s] + d0;
      xa_s[s] = *reinterpret_cast<const float4*>(xp);
      xb_s[s] = *reinterpret_cast<const float4*>(xp + 4);
    }
  }

#pragma unroll
  for (int s = 0; s < MAX_S; ++s) {
    if (s >= S) break;
    const float4 xa = xa_s[s];
    const float4 xb = xb_s[s];

    float ss = xa.x * xa.x + xa.y * xa.y + xa.z * xa.z + xa.w * xa.w
             + xb.x * xb.x + xb.y * xb.y + xb.z * xb.z + xb.w * xb.w;
    ss = warp_sum32(ss);
    if (lane == 0) sm_ss[s][warp] = ss;

#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      float4 qa, qb;
      if constexpr (CACHE_Q) {
        qa = qa_reg[q];
        qb = qb_reg[q];
      } else {
        qa = *reinterpret_cast<const float4*>(Q + size_t(q) * 2304 + d0);
        qb = *reinterpret_cast<const float4*>(Q + size_t(q) * 2304 + d0 + 4);
      }
      float dot = xa.x * qa.x + xa.y * qa.y + xa.z * qa.z + xa.w * qa.w
                + xb.x * qb.x + xb.y * qb.y + xb.z * qb.z + xb.w * qb.w;
      dot = warp_sum32(dot);
      if (lane == 0) sm_dot[q][s][warp] = dot;
    }
  }
  __syncthreads();

  if (tid < S) {
    const int s = tid;
    float tot_ss = 0.0f;
#pragma unroll
    for (int ww = 0; ww < 9; ++ww) tot_ss += sm_ss[s][ww];
    const float inv = rsqrtf(tot_ss * (1.0f / 2304.0f) + 1.0e-6f);
    sm_inv[s] = inv;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      float tot_d = 0.0f;
#pragma unroll
      for (int ww = 0; ww < 9; ++ww) tot_d += sm_dot[q][s][ww];
      sm_sc[q][s] = tot_d * inv * INV_48;
    }
  }
  __syncwarp();

  if (tid < NQ) {
    const int q = tid;
    float mx = -1.0e30f;
    float sc[MAX_S];
#pragma unroll
    for (int s = 0; s < MAX_S; ++s) {
      if (s >= S) break;
      sc[s] = sm_sc[q][s];
      mx = fmaxf(mx, sc[s]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < MAX_S; ++s) {
      if (s >= S) break;
      sc[s] = expf(sc[s] - mx);
      sum += sc[s];
    }
    const float inv_sum = 1.0f / sum;
#pragma unroll
    for (int s = 0; s < MAX_S; ++s) {
      if (s >= S) break;
      sm_w[q][s] = sc[s] * inv_sum * sm_inv[s];
    }
  }
  __syncthreads();

#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll
    for (int s = 0; s < MAX_S; ++s) {
      if (s >= S) break;
      const float w = sm_w[q][s];
      const float4 xa = xa_s[s];
      const float4 xb = xb_s[s];
      a0 = fmaf(w, xa.x, a0);
      a1 = fmaf(w, xa.y, a1);
      a2 = fmaf(w, xa.z, a2);
      a3 = fmaf(w, xa.w, a3);
      b0 = fmaf(w, xb.x, b0);
      b1 = fmaf(w, xb.y, b1);
      b2 = fmaf(w, xb.z, b2);
      b3 = fmaf(w, xb.w, b3);
    }
    float* op = OUT + (int64_t(t) * NQ + q) * 2304 + d0;
    *reinterpret_cast<float4*>(op) = make_float4(a0, a1, a2, a3);
    *reinterpret_cast<float4*>(op + 4) = make_float4(b0, b1, b2, b3);
  }
}

template <int NQ>
int launch_mix_rdna_2304(const MixPtrs& sp, int S, const float* qp, float* op, int T, cudaStream_t stream) {
  if (S <= 2) {
    mix_rdna_2304_kernel<NQ, 2><<<dim3(T), dim3(288), 0, stream>>>(sp, S, qp, op);
  } else if (S <= 4) {
    mix_rdna_2304_kernel<NQ, 4><<<dim3(T), dim3(288), 0, stream>>>(sp, S, qp, op);
  } else {
    mix_rdna_2304_kernel<NQ, 8><<<dim3(T), dim3(288), 0, stream>>>(sp, S, qp, op);
  }
  return int(cudaGetLastError());
}

}  // namespace

extern "C" int inkling_mix_rdna_2304(
    const void* const* ptrs, const int* strides, int S,
    const void* query, int nq, void* out, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || S < 1 || S > 8 || nq < 1 || nq > 4) return int(cudaErrorInvalidValue);
  MixPtrs sp;
  for (int s = 0; s < 8; ++s) {
    sp.p[s] = (s < S) ? reinterpret_cast<const float*>(ptrs[s]) : nullptr;
    sp.st[s] = (s < S) ? strides[s] : 0;
  }
  auto qp = reinterpret_cast<const float*>(query);
  auto op = reinterpret_cast<float*>(out);
  if (nq == 1) return launch_mix_rdna_2304<1>(sp, S, qp, op, T, stream);
  if (nq == 2) return launch_mix_rdna_2304<2>(sp, S, qp, op, T, stream);
  if (nq == 3) return launch_mix_rdna_2304<3>(sp, S, qp, op, T, stream);
  return launch_mix_rdna_2304<4>(sp, S, qp, op, T, stream);
}

// ============================================================================
// decode_pre_attn_fused_kernel with a KV head's K and V in two workgroups
// ============================================================================
// The original runs a KV head's K (conv, clip, store) and then its V (conv, rms, store) in one wave: 24 strided 16-bit
// state loads and stores each, one after the other.  K (state channels 0 .. 1023, cache 0 .. 127) and V (channels
// 1024 .. 2047, cache 128 .. 255) share nothing, so here grid (T, 40): blocks 0 .. 23 the query heads as before,
// 24 .. 31 the K heads, 32 .. 39 the V heads.  The same arithmetic per value: the same bits.
namespace {

template <typename ActT, typename StT, bool HasDyn, bool Full>
__global__ void __launch_bounds__(32)
decode_pre_attn_split_rdna_kernel(
    const ActT* __restrict__ Q_in, int stride_qin,
    const ActT* __restrict__ KP_in, int stride_kp,
    const ActT* __restrict__ VP_in, int stride_vp,
    const ActT* __restrict__ REL_in, int stride_relin,
    const ActT* __restrict__ DK_in, int stride_dk,
    const ActT* __restrict__ DV_in, int stride_dv,
    const float* __restrict__ K_CONV,
    const float* __restrict__ V_CONV,
    const float* __restrict__ Q_CLIP,
    const float* __restrict__ REL_CLIP,
    const float* __restrict__ TAU,
    StT* __restrict__ ST, int64_t stride_sb, int64_t stride_sc, int64_t stride_sk,
    const void* __restrict__ SIDX, int stride_sidx, int sidx_is_i64,
    ActT* __restrict__ CACHE, int64_t stride_cb, int64_t stride_ch, int64_t stride_cn,
    const int64_t* __restrict__ SLOT_MAP,
    float* __restrict__ Q_out,
    float* __restrict__ REL_out,
    float qk_clip, float rel_clip_thr, float eps) {
  const int t = blockIdx.x;
  const int b = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31

  pdl_wait();

  if (b < 24) {
    // --- Query head h = b (128 dims -> 4 dims/lane) + REL head h = b (16 dims -> lanes 0..15) ---
    const int h = b;
    const int d0 = lane * 4;
    float qv[4];
    load4_16(Q_in + int64_t(t) * stride_qin + h * 128 + d0, qv);
    const float4 qc = *reinterpret_cast<const float4*>(Q_CLIP + h * 128 + d0);
    qv[0] *= qc.x; qv[1] *= qc.y; qv[2] *= qc.z; qv[3] *= qc.w;
    const float ss_q = warp_sum32(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3]);
    float sq = fminf(1.0f, qk_clip / (sqrtf(ss_q) + 1.0e-6f));
    const float tau_v = Full ? __ldg(TAU + t) : 1.0f;
    sq *= tau_v;
    *reinterpret_cast<float4*>(Q_out + (int64_t(t) * 24 + h) * 128 + d0) =
        make_float4(qv[0] * sq, qv[1] * sq, qv[2] * sq, qv[3] * sq);

    if (lane < 16) {
      float rv = read_elem(REL_in + int64_t(t) * stride_relin + h * 16 + lane);
      rv *= __ldg(REL_CLIP + h * 16 + lane);
      const float ss_r = halfwarp_sum16_lo(rv * rv);
      float sr = fminf(1.0f, rel_clip_thr / (sqrtf(ss_r) + 1.0e-6f));
      sr *= tau_v;
      REL_out[(int64_t(t) * 24 + h) * 16 + lane] = rv * sr;
    }
    pdl_trigger();
    return;
  }

  // --- KV head kvh: its K in block 24 + kvh, its V in block 32 + kvh ---
  const bool is_v = b >= 32;
  const int kvh = is_v ? b - 32 : b - 24;
  const int64_t sidx = sidx_is_i64
      ? reinterpret_cast<const int64_t*>(SIDX)[int64_t(t) * stride_sidx]
      : int64_t(reinterpret_cast<const int32_t*>(SIDX)[int64_t(t) * stride_sidx]);
  const int64_t slot = SLOT_MAP[t];
  const int c0 = kvh * 128 + lane * 4;
  constexpr float conv_scale = HasDyn ? INV_SQRT9 : INV_SQRT5;

  // Dynamic taps for this KV head (4 lags), shared across all 32 lanes
  float dkt[4], dvt[4];
  if constexpr (HasDyn) {
    if (is_v) {
      load4_16(DV_in + int64_t(t) * stride_dv + kvh * 4, dvt);
    } else {
      load4_16(DK_in + int64_t(t) * stride_dk + kvh * 4, dkt);
    }
  }
  ActT* dst = nullptr;
  if (slot >= 0) {
    const int64_t blk = slot >> 4;
    const int64_t off = slot & 15;
    dst = CACHE + blk * stride_cb + int64_t(kvh) * stride_ch + off * stride_cn;
  }

  if (!is_v) {
    // --- K: 4-tap conv (offset 0) + clip_rows(qk_clip) + direct 16-bit store to KV cache ---
    float kxin[4];
    load4_16(KP_in + int64_t(t) * stride_kp + c0, kxin);
    float kv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = c0 + i;
      const float x = kxin[i];
      const float4 w = *reinterpret_cast<const float4*>(K_CONV + c * 4);
      StT* stp = ST + sidx * stride_sb + int64_t(c) * stride_sc;
      const float h2 = read_elem(stp + 2 * stride_sk);
      const float h1 = read_elem(stp + 1 * stride_sk);
      const float h0 = read_elem(stp + 0 * stride_sk);
      float acc = x * w.w;
      if constexpr (HasDyn) acc = fmaf(x, dkt[0], acc);
      acc = fmaf(h2, w.z, acc);
      if constexpr (HasDyn) acc = fmaf(h2, dkt[1], acc);
      acc = fmaf(h1, w.y, acc);
      if constexpr (HasDyn) acc = fmaf(h1, dkt[2], acc);
      acc = fmaf(h0, w.x, acc);
      if constexpr (HasDyn) acc = fmaf(h0, dkt[3], acc);
      write_elem(stp + 2 * stride_sk, x);
      write_elem(stp + 1 * stride_sk, h2);
      write_elem(stp + 0 * stride_sk, h1);
      kv[i] = (x + acc) * conv_scale;
    }
    const float ss_k = warp_sum32(kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3]);
    const float sk = fminf(1.0f, qk_clip / (sqrtf(ss_k) + 1.0e-6f));
#pragma unroll
    for (int i = 0; i < 4; ++i) kv[i] *= sk;
    if (dst != nullptr) store4_16(dst + lane * 4, kv);
    pdl_trigger();
    return;
  }

  // --- V: 4-tap conv (offset 1024) + rms(eps) + direct 16-bit store to KV cache ---
  float vxin[4];
  load4_16(VP_in + int64_t(t) * stride_vp + c0, vxin);
  float vv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = c0 + i;
    const float x = vxin[i];
    const float4 w = *reinterpret_cast<const float4*>(V_CONV + c * 4);
    StT* stp = ST + sidx * stride_sb + int64_t(1024 + c) * stride_sc;
    const float h2 = read_elem(stp + 2 * stride_sk);
    const float h1 = read_elem(stp + 1 * stride_sk);
    const float h0 = read_elem(stp + 0 * stride_sk);
    float acc = x * w.w;
    if constexpr (HasDyn) acc = fmaf(x, dvt[0], acc);
    acc = fmaf(h2, w.z, acc);
    if constexpr (HasDyn) acc = fmaf(h2, dvt[1], acc);
    acc = fmaf(h1, w.y, acc);
    if constexpr (HasDyn) acc = fmaf(h1, dvt[2], acc);
    acc = fmaf(h0, w.x, acc);
    if constexpr (HasDyn) acc = fmaf(h0, dvt[3], acc);
    write_elem(stp + 2 * stride_sk, x);
    write_elem(stp + 1 * stride_sk, h2);
    write_elem(stp + 0 * stride_sk, h1);
    vv[i] = (x + acc) * conv_scale;
  }
  const float ss_v = warp_sum32(vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2] + vv[3] * vv[3]);
  const float inv_v = rsqrtf(ss_v * (1.0f / 128.0f) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) vv[i] *= inv_v;

  if (dst != nullptr) store4_16(dst + 128 + lane * 4, vv);
  pdl_trigger();
}

template <typename ActT>
int run_decode_pre_attn_split_rdna(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_16, long long stride_sb, long long stride_sc, long long stride_sk,
    const void* sidx, int stride_sidx, int sidx_is_i64,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
#define LAUNCH_PA_SPLIT(STT, HD, FL) \
  return launch_k(decode_pre_attn_split_rdna_kernel<ActT, STT, HD, FL>, dim3(T, 40), dim3(32), 0, stream, \
                  reinterpret_cast<const ActT*>(q_in), stride_qin, \
                  reinterpret_cast<const ActT*>(kp_in), stride_kp, \
                  reinterpret_cast<const ActT*>(vp_in), stride_vp, \
                  reinterpret_cast<const ActT*>(rel_in), stride_relin, \
                  reinterpret_cast<const ActT*>(dk_in), stride_dk, \
                  reinterpret_cast<const ActT*>(dv_in), stride_dv, \
                  reinterpret_cast<const float*>(k_conv), reinterpret_cast<const float*>(v_conv), \
                  reinterpret_cast<const float*>(q_clip), reinterpret_cast<const float*>(rel_clip), \
                  reinterpret_cast<const float*>(tau), \
                  reinterpret_cast<STT*>(st), int64_t(stride_sb), int64_t(stride_sc), int64_t(stride_sk), \
                  sidx, stride_sidx, sidx_is_i64, \
                  reinterpret_cast<ActT*>(cache), int64_t(stride_cb), int64_t(stride_ch), int64_t(stride_cn), \
                  reinterpret_cast<const int64_t*>(slot_map), \
                  reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(rel_out), \
                  qk_clip, rel_clip_thr, eps)
  if (st_is_16) {
    if (has_dyn) {
      if (is_full) { LAUNCH_PA_SPLIT(ActT, true, true); }
      else { LAUNCH_PA_SPLIT(ActT, true, false); }
    } else {
      if (is_full) { LAUNCH_PA_SPLIT(ActT, false, true); }
      else { LAUNCH_PA_SPLIT(ActT, false, false); }
    }
  } else {
    if (has_dyn) {
      if (is_full) { LAUNCH_PA_SPLIT(float, true, true); }
      else { LAUNCH_PA_SPLIT(float, true, false); }
    } else {
      if (is_full) { LAUNCH_PA_SPLIT(float, false, true); }
      else { LAUNCH_PA_SPLIT(float, false, false); }
    }
  }
#undef LAUNCH_PA_SPLIT
}

}  // namespace

extern "C" int inkling_decode_pre_attn_split_rdna(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_bf16, long long stride_sb, long long stride_sc, long long stride_sk,
    const void* sidx, int stride_sidx, int sidx_is_i64,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, void* stream_pointer) {
  return run_decode_pre_attn_split_rdna<__nv_bfloat16>(
      q_in, stride_qin, kp_in, stride_kp, vp_in, stride_vp, rel_in, stride_relin,
      dk_in, stride_dk, dv_in, stride_dv, k_conv, v_conv, q_clip, rel_clip, tau,
      st, st_is_bf16, stride_sb, stride_sc, stride_sk, sidx, stride_sidx, sidx_is_i64,
      cache, stride_cb, stride_ch, stride_cn, slot_map, q_out, rel_out,
      qk_clip, rel_clip_thr, eps, has_dyn, is_full, T, stream_pointer);
}

extern "C" int inkling_decode_pre_attn_split_rdna_f16(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_f16, long long stride_sb, long long stride_sc, long long stride_sk,
    const void* sidx, int stride_sidx, int sidx_is_i64,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, void* stream_pointer) {
  return run_decode_pre_attn_split_rdna<__half>(
      q_in, stride_qin, kp_in, stride_kp, vp_in, stride_vp, rel_in, stride_relin,
      dk_in, stride_dk, dv_in, stride_dv, k_conv, v_conv, q_clip, rel_clip, tau,
      st, st_is_f16, stride_sb, stride_sc, stride_sk, sidx, stride_sidx, sidx_is_i64,
      cache, stride_cb, stride_ch, stride_cn, slot_map, q_out, rel_out,
      qk_clip, rel_clip_thr, eps, has_dyn, is_full, T, stream_pointer);
}

// verify_pre_attn_fused_kernel the same way: grid (max(T, requests), 40), blocks 24 .. 31 a request's K heads (state
// history, conv over its rows, clip, cache store), 32 .. 39 its V heads.  The same arithmetic per value.
namespace {

template <typename ActT, typename StT, bool HasDyn, bool Full>
__global__ void __launch_bounds__(32)
verify_pre_attn_split_rdna_kernel(
    const ActT* __restrict__ Q_in, int stride_qin,
    const ActT* __restrict__ KP_in, int stride_kp,
    const ActT* __restrict__ VP_in, int stride_vp,
    const ActT* __restrict__ REL_in, int stride_relin,
    const ActT* __restrict__ DK_in, int stride_dk,
    const ActT* __restrict__ DV_in, int stride_dv,
    const float* __restrict__ K_CONV,
    const float* __restrict__ V_CONV,
    const float* __restrict__ Q_CLIP,
    const float* __restrict__ REL_CLIP,
    const float* __restrict__ TAU,
    StT* __restrict__ ST, int64_t stride_sb, int64_t stride_sc, int64_t stride_sk, int width,
    const void* __restrict__ SLOTS, int stride_slots, int slots_is_i64,
    const int* __restrict__ OFFSETS,
    const int* __restrict__ SEQ,
    const int* __restrict__ ACCEPTED,
    const uint8_t* __restrict__ VERIFY,
    ActT* __restrict__ CACHE, int64_t stride_cb, int64_t stride_ch, int64_t stride_cn,
    const int64_t* __restrict__ SLOT_MAP,
    float* __restrict__ Q_out,
    float* __restrict__ REL_out,
    float qk_clip, float rel_clip_thr, float eps,
    int T, int num_reqs) {
  const int bx = blockIdx.x;
  const int b = blockIdx.y;
  const int lane = threadIdx.x;

  pdl_wait();

  if (b < 24) {
    if (bx >= T) {
      pdl_trigger();
      return;
    }
    const int t = bx;
    const int h = b;
    const int d0 = lane * 4;
    float qv[4];
    load4_16(Q_in + int64_t(t) * stride_qin + h * 128 + d0, qv);
    const float4 qc = *reinterpret_cast<const float4*>(Q_CLIP + h * 128 + d0);
    qv[0] *= qc.x; qv[1] *= qc.y; qv[2] *= qc.z; qv[3] *= qc.w;
    const float ss_q = warp_sum32(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3]);
    float sq = fminf(1.0f, qk_clip / (sqrtf(ss_q) + 1.0e-6f));
    const float tau_v = Full ? __ldg(TAU + t) : 1.0f;
    sq *= tau_v;
    *reinterpret_cast<float4*>(Q_out + (int64_t(t) * 24 + h) * 128 + d0) =
        make_float4(qv[0] * sq, qv[1] * sq, qv[2] * sq, qv[3] * sq);

    if (lane < 16) {
      float rv = read_elem(REL_in + int64_t(t) * stride_relin + h * 16 + lane);
      rv *= __ldg(REL_CLIP + h * 16 + lane);
      const float ss_r = halfwarp_sum16_lo(rv * rv);
      float sr = fminf(1.0f, rel_clip_thr / (sqrtf(ss_r) + 1.0e-6f));
      sr *= tau_v;
      REL_out[(int64_t(t) * 24 + h) * 16 + lane] = rv * sr;
    }
    pdl_trigger();
    return;
  }

  if (bx >= num_reqs) {
    pdl_trigger();
    return;
  }
  const int r = bx;
  const bool is_v = b >= 32;   // a KV head's K in block 24 + kvh, its V in block 32 + kvh
  const int kvh = is_v ? b - 32 : b - 24;
  const int start = OFFSETS[r];
  const int qlen = OFFSETS[r + 1] - start;
  const int64_t sidx = slots_is_i64
      ? reinterpret_cast<const int64_t*>(SLOTS)[int64_t(r) * stride_slots]
      : int64_t(reinterpret_cast<const int32_t*>(SLOTS)[int64_t(r) * stride_slots]);
  if (qlen <= 0 || sidx <= 0) {
    pdl_trigger();
    return;
  }
  const bool has_init = (SEQ[r] > qlen);
  const bool is_verify = (VERIFY != nullptr && VERIFY[r] != 0);
  int hist = 0;
  if (is_verify && ACCEPTED != nullptr) {
    const int a = ACCEPTED[r] - 1;
    const int mx_h = width - 3;
    hist = a < 0 ? 0 : (a > mx_h ? mx_h : a);
  }

  const int c0 = kvh * 128 + lane * 4;
  constexpr float conv_scale = HasDyn ? INV_SQRT9 : INV_SQRT5;

  if (!is_v) {
    float4 wk[4];
    float kh0[4], kh1[4], kh2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = c0 + i;
      wk[i] = *reinterpret_cast<const float4*>(K_CONV + c * 4);
      StT* kstp = ST + sidx * stride_sb + int64_t(c) * stride_sc;
      if (has_init) {
        kh0[i] = read_elem(kstp + int64_t(hist + 0) * stride_sk);
        kh1[i] = read_elem(kstp + int64_t(hist + 1) * stride_sk);
        kh2[i] = read_elem(kstp + int64_t(hist + 2) * stride_sk);
      } else {
        kh0[i] = kh1[i] = kh2[i] = 0.0f;
      }
      if (is_verify) {
        write_elem(kstp + 0 * stride_sk, kh1[i]);
        write_elem(kstp + 1 * stride_sk, kh2[i]);
      }
    }

    for (int pos = 0; pos < qlen; ++pos) {
      const int t = start + pos;
      if (t >= T) break;
      float dkt[4];
      if constexpr (HasDyn) {
        load4_16(DK_in + int64_t(t) * stride_dk + kvh * 4, dkt);
      }

      float kxin[4], kv[4];
      load4_16(KP_in + int64_t(t) * stride_kp + c0, kxin);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float x = kxin[i];
        const float4 w = wk[i];
        float acc = x * w.w;
        if constexpr (HasDyn) acc = fmaf(x, dkt[0], acc);
        acc = fmaf(kh2[i], w.z, acc);
        if constexpr (HasDyn) acc = fmaf(kh2[i], dkt[1], acc);
        acc = fmaf(kh1[i], w.y, acc);
        if constexpr (HasDyn) acc = fmaf(kh1[i], dkt[2], acc);
        acc = fmaf(kh0[i], w.x, acc);
        if constexpr (HasDyn) acc = fmaf(kh0[i], dkt[3], acc);
        kv[i] = (x + acc) * conv_scale;
        kh0[i] = kh1[i];
        kh1[i] = kh2[i];
        kh2[i] = is_verify ? round_st<StT>(x) : x;
        if (is_verify && (2 + pos < width)) {
          StT* kstp = ST + sidx * stride_sb + int64_t(c0 + i) * stride_sc;
          write_elem(kstp + int64_t(2 + pos) * stride_sk, x);
        }
      }
      const float ss_k = warp_sum32(kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3]);
      const float sk = fminf(1.0f, qk_clip / (sqrtf(ss_k) + 1.0e-6f));
#pragma unroll
      for (int i = 0; i < 4; ++i) kv[i] *= sk;

      const int64_t kv_slot = SLOT_MAP[t];
      if (kv_slot >= 0) {
        const int64_t blk = kv_slot >> 4;
        const int64_t off = kv_slot & 15;
        ActT* dst = CACHE + blk * stride_cb + int64_t(kvh) * stride_ch + off * stride_cn;
        store4_16(dst + lane * 4, kv);
      }
    }

    if (is_verify) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        StT* kstp = ST + sidx * stride_sb + int64_t(c0 + i) * stride_sc;
        for (int col = 2 + qlen; col < width; ++col) {
          write_elem(kstp + int64_t(col) * stride_sk, 0.0f);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        StT* kstp = ST + sidx * stride_sb + int64_t(c0 + i) * stride_sc;
        write_elem(kstp + 0 * stride_sk, kh0[i]);
        write_elem(kstp + 1 * stride_sk, kh1[i]);
        write_elem(kstp + 2 * stride_sk, kh2[i]);
        for (int col = 3; col < width; ++col) {
          write_elem(kstp + int64_t(col) * stride_sk, 0.0f);
        }
      }
    }
    pdl_trigger();
    return;
  }

  float4 wv[4];
  float vh0[4], vh1[4], vh2[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = c0 + i;
    wv[i] = *reinterpret_cast<const float4*>(V_CONV + c * 4);
    StT* vstp = ST + sidx * stride_sb + int64_t(1024 + c) * stride_sc;
    if (has_init) {
      vh0[i] = read_elem(vstp + int64_t(hist + 0) * stride_sk);
      vh1[i] = read_elem(vstp + int64_t(hist + 1) * stride_sk);
      vh2[i] = read_elem(vstp + int64_t(hist + 2) * stride_sk);
    } else {
      vh0[i] = vh1[i] = vh2[i] = 0.0f;
    }
    if (is_verify) {
      write_elem(vstp + 0 * stride_sk, vh1[i]);
      write_elem(vstp + 1 * stride_sk, vh2[i]);
    }
  }

  for (int pos = 0; pos < qlen; ++pos) {
    const int t = start + pos;
    if (t >= T) break;
    float dvt[4];
    if constexpr (HasDyn) {
      load4_16(DV_in + int64_t(t) * stride_dv + kvh * 4, dvt);
    }

    float vxin[4], vv[4];
    load4_16(VP_in + int64_t(t) * stride_vp + c0, vxin);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float x = vxin[i];
      const float4 w = wv[i];
      float acc = x * w.w;
      if constexpr (HasDyn) acc = fmaf(x, dvt[0], acc);
      acc = fmaf(vh2[i], w.z, acc);
      if constexpr (HasDyn) acc = fmaf(vh2[i], dvt[1], acc);
      acc = fmaf(vh1[i], w.y, acc);
      if constexpr (HasDyn) acc = fmaf(vh1[i], dvt[2], acc);
      acc = fmaf(vh0[i], w.x, acc);
      if constexpr (HasDyn) acc = fmaf(vh0[i], dvt[3], acc);
      vv[i] = (x + acc) * conv_scale;
      vh0[i] = vh1[i];
      vh1[i] = vh2[i];
      vh2[i] = is_verify ? round_st<StT>(x) : x;
      if (is_verify && (2 + pos < width)) {
        StT* vstp = ST + sidx * stride_sb + int64_t(1024 + c0 + i) * stride_sc;
        write_elem(vstp + int64_t(2 + pos) * stride_sk, x);
      }
    }
    const float ss_v = warp_sum32(vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2] + vv[3] * vv[3]);
    const float inv_v = rsqrtf(ss_v * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) vv[i] *= inv_v;

    const int64_t kv_slot = SLOT_MAP[t];
    if (kv_slot >= 0) {
      const int64_t blk = kv_slot >> 4;
      const int64_t off = kv_slot & 15;
      ActT* dst = CACHE + blk * stride_cb + int64_t(kvh) * stride_ch + off * stride_cn;
      store4_16(dst + 128 + lane * 4, vv);
    }
  }

  if (is_verify) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      StT* vstp = ST + sidx * stride_sb + int64_t(1024 + c0 + i) * stride_sc;
      for (int col = 2 + qlen; col < width; ++col) {
        write_elem(vstp + int64_t(col) * stride_sk, 0.0f);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      StT* vstp = ST + sidx * stride_sb + int64_t(1024 + c0 + i) * stride_sc;
      write_elem(vstp + 0 * stride_sk, vh0[i]);
      write_elem(vstp + 1 * stride_sk, vh1[i]);
      write_elem(vstp + 2 * stride_sk, vh2[i]);
      for (int col = 3; col < width; ++col) {
        write_elem(vstp + int64_t(col) * stride_sk, 0.0f);
      }
    }
  }
  pdl_trigger();
}

template <typename ActT>
int run_verify_pre_attn_split_rdna(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_16, long long stride_sb, long long stride_sc, long long stride_sk, int width,
    const void* slots, int stride_slots, int slots_is_i64,
    const void* offsets, const void* seq, const void* accepted, const void* verify,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, int num_reqs, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || num_reqs < 1 || width < 3) return int(cudaErrorInvalidValue);
  const int gx = T > num_reqs ? T : num_reqs;
#define LAUNCH_VPA_SPLIT(STT, HD, FL) \
  return launch_k(verify_pre_attn_split_rdna_kernel<ActT, STT, HD, FL>, dim3(gx, 40), dim3(32), 0, stream, \
                  reinterpret_cast<const ActT*>(q_in), stride_qin, \
                  reinterpret_cast<const ActT*>(kp_in), stride_kp, \
                  reinterpret_cast<const ActT*>(vp_in), stride_vp, \
                  reinterpret_cast<const ActT*>(rel_in), stride_relin, \
                  reinterpret_cast<const ActT*>(dk_in), stride_dk, \
                  reinterpret_cast<const ActT*>(dv_in), stride_dv, \
                  reinterpret_cast<const float*>(k_conv), reinterpret_cast<const float*>(v_conv), \
                  reinterpret_cast<const float*>(q_clip), reinterpret_cast<const float*>(rel_clip), \
                  reinterpret_cast<const float*>(tau), \
                  reinterpret_cast<STT*>(st), int64_t(stride_sb), int64_t(stride_sc), int64_t(stride_sk), width, \
                  slots, stride_slots, slots_is_i64, \
                  reinterpret_cast<const int*>(offsets), reinterpret_cast<const int*>(seq), \
                  reinterpret_cast<const int*>(accepted), reinterpret_cast<const uint8_t*>(verify), \
                  reinterpret_cast<ActT*>(cache), int64_t(stride_cb), int64_t(stride_ch), int64_t(stride_cn), \
                  reinterpret_cast<const int64_t*>(slot_map), \
                  reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(rel_out), \
                  qk_clip, rel_clip_thr, eps, T, num_reqs)
  if (st_is_16) {
    if (has_dyn) {
      if (is_full) { LAUNCH_VPA_SPLIT(ActT, true, true); }
      else { LAUNCH_VPA_SPLIT(ActT, true, false); }
    } else {
      if (is_full) { LAUNCH_VPA_SPLIT(ActT, false, true); }
      else { LAUNCH_VPA_SPLIT(ActT, false, false); }
    }
  } else {
    if (has_dyn) {
      if (is_full) { LAUNCH_VPA_SPLIT(float, true, true); }
      else { LAUNCH_VPA_SPLIT(float, true, false); }
    } else {
      if (is_full) { LAUNCH_VPA_SPLIT(float, false, true); }
      else { LAUNCH_VPA_SPLIT(float, false, false); }
    }
  }
#undef LAUNCH_VPA_SPLIT
}

}  // namespace

extern "C" int inkling_verify_pre_attn_split_rdna(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_bf16, long long stride_sb, long long stride_sc, long long stride_sk, int width,
    const void* slots, int stride_slots, int slots_is_i64,
    const void* offsets, const void* seq, const void* accepted, const void* verify,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, int num_reqs, void* stream_pointer) {
  return run_verify_pre_attn_split_rdna<__nv_bfloat16>(
      q_in, stride_qin, kp_in, stride_kp, vp_in, stride_vp, rel_in, stride_relin,
      dk_in, stride_dk, dv_in, stride_dv, k_conv, v_conv, q_clip, rel_clip, tau,
      st, st_is_bf16, stride_sb, stride_sc, stride_sk, width,
      slots, stride_slots, slots_is_i64, offsets, seq, accepted, verify,
      cache, stride_cb, stride_ch, stride_cn, slot_map, q_out, rel_out,
      qk_clip, rel_clip_thr, eps, has_dyn, is_full, T, num_reqs, stream_pointer);
}

extern "C" int inkling_verify_pre_attn_split_rdna_f16(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_f16, long long stride_sb, long long stride_sc, long long stride_sk, int width,
    const void* slots, int stride_slots, int slots_is_i64,
    const void* offsets, const void* seq, const void* accepted, const void* verify,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, int num_reqs, void* stream_pointer) {
  return run_verify_pre_attn_split_rdna<__half>(
      q_in, stride_qin, kp_in, stride_kp, vp_in, stride_vp, rel_in, stride_relin,
      dk_in, stride_dk, dv_in, stride_dv, k_conv, v_conv, q_clip, rel_clip, tau,
      st, st_is_f16, stride_sb, stride_sc, stride_sk, width,
      slots, stride_slots, slots_is_i64, offsets, seq, accepted, verify,
      cache, stride_cb, stride_ch, stride_cn, slot_map, q_out, rel_out,
      qk_clip, rel_clip_thr, eps, has_dyn, is_full, T, num_reqs, stream_pointer);
}

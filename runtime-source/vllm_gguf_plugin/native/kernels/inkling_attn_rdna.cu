// SPDX-License-Identifier: Apache-2.0
// RDNA 3 (ROCm, gfx11) split-KV attention reduce kernels for Inkling-2-Mini.
// This translation unit includes inkling_attn_cuda.cu unchanged (preserving its SHA-256 and exporting all of its
// entry points) and adds wave-0 active-split compacted reduce kernels for S <= 32:
//   - Wave 0 computes the max across S splits in 5 warp shuffles (instead of S serial LDS reads per thread),
//     compacts only active splits (w > 0) in ascending split order via __ballot/__popc, and computes den once.
//   - One workgroup barrier (instead of two), then all 128 threads accumulate only active splits without branches.
//   - Bit-identical (0 ULP) to inkling_flash_decode_reduce_kernel and inkling_flash_verify_reduce_kernel.
// and decode attention with that reduce in the same launch (inkling_flash_decode_g3_fused_rdna).
#include "inkling_attn_cuda.cu"

#if !defined(__HIP_PLATFORM_AMD__)
#error "inkling_attn_rdna.cu is built with hipcc for AMD GPUs only"
#endif

namespace {

// The attention gate and the gated output's ggml q8_1 in the reduce (gate_attn_3072_q8_1_rdna_kernel's values, bit for
// bit): a workgroup holds one head's 128 outputs, a wave one 32-value q8_1 block, so the block's maximum, its sum (the
// same 16, 8, 4, 2, 1 tree) and the packed bytes come from wave shuffles.  gate_row / out_row [3072] (16-bit), q_row
// [96 blocks of 9 int32] of this token.
template <typename T16>
__device__ __forceinline__ void reduce_gate_q8_1_store(float att, const T16* __restrict__ gate_row,
                                                       T16* __restrict__ out_row, int32_t* __restrict__ q_row,
                                                       int head, int tid) {
  const int lane = tid & 31;
  const int elem = head * 128 + tid;
  const float g = scalar_to_f32(gate_row[elem]);
  const float ov = att / (1.0f + expf(-g));
  T16 o;
  if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
    o = __float2bfloat16_rn(ov);
  } else {
    o = __float2half_rn(ov);
  }
  const float qv = scalar_to_f32(o);
  uint16_t ob;
  __builtin_memcpy(&ob, &o, sizeof(ob));
  uint32_t pair = uint32_t(ob);
  pair |= __shfl_xor_sync(0xffffffffu, pair, 1) << 16;
  const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, pair, 2);
  if ((lane & 3) == 0) {
    *reinterpret_cast<uint2*>(out_row + elem) = make_uint2(pair, pair_hi);
  }
  float amax = fabsf(qv);
  float sum = qv;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    sum += __shfl_xor_sync(0xffffffffu, sum, mask);
  }
  const float d = amax / 127.0f;
  uint32_t q = (amax != 0.0f) ? uint32_t(uint8_t(static_cast<int8_t>(roundf(qv / d)))) : 0u;
  q |= __shfl_xor_sync(0xffffffffu, q, 1) << 8;
  q |= __shfl_xor_sync(0xffffffffu, q, 2) << 16;
  int32_t* blk = q_row + (elem >> 5) * 9;
  if ((lane & 3) == 0) {
    blk[1 + (lane >> 2)] = int32_t(q);
  }
  if (lane == 0) {
    __half ds_h[2] = {__float2half(d), __float2half(sum)};
    int32_t ds_bits;
    __builtin_memcpy(&ds_bits, ds_h, sizeof(ds_bits));
    blk[0] = ds_bits;
  }
}

// GT float: the float32 output to OUT; GT a 16-bit type: GATE [T, 3072] applied, OUT16 [T, 3072] and QOUT [T, 864]
// written (reduce_gate_q8_1_store), OUT unused.
template <typename SinkT, int S, typename GT>
__global__ void __launch_bounds__(128)
inkling_flash_decode_reduce_rdna_kernel(
    const float* __restrict__ ML,
    const float* __restrict__ ACC,
    const int* __restrict__ QSL,
    const SinkT* __restrict__ SINK,
    float* __restrict__ OUT,
    int stride_sink_t, int stride_ot, int stride_oh,
    const GT* __restrict__ GATE, GT* __restrict__ OUT16, int32_t* __restrict__ QOUT) {
  static_assert(S > 1 && S <= 32, "wave-0 compacted reduce requires 2 <= S <= 32");
  __shared__ int sm_act_s[S];
  __shared__ float sm_act_w[S];
  __shared__ float sm_act_l[S];
  __shared__ float sm_den;
  __shared__ int sm_n_act;

  const int req = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;

  const int q_start = QSL[req];
  const int q_len = QSL[req + 1] - q_start;
  if (q_len <= 0) return;

  const int64_t base_slot = (int64_t(req) * 24 + head) * S;
  if (tid < 32) {
    const float sk = scalar_to_f32(SINK[int64_t(q_start) * stride_sink_t + head]) * LOG2E;
    float mv = -3.402823466e+38f;
    float lv = 0.0f;
    if (tid < S) {
      mv = ML[2 * (base_slot + tid)];
      lv = ML[2 * (base_slot + tid) + 1];
    }
    float mx = mv;
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    const float big = fmaxf(sk, mx);
    const float wv = (tid < S && lv > 0.0f) ? exp2f(mv - big) : 0.0f;
    const bool active = (tid < S) && (wv > 0.0f);
    const unsigned active_mask = static_cast<unsigned>(__ballot(active));
    const int n_act = __popc(active_mask);
    if (active) {
      const int pos = __popc(active_mask & ((1u << tid) - 1u));
      sm_act_s[pos] = tid;
      sm_act_w[pos] = wv;
      sm_act_l[pos] = lv;
    }
    __syncwarp();
    if (tid == 0) {
      float den = exp2f(sk - big);
      for (int j = 0; j < n_act; ++j) {
        den = fmaf(sm_act_l[j], sm_act_w[j], den);
      }
      sm_den = den;
      sm_n_act = n_act;
    }
  }
  __syncthreads();

  const int n_act = sm_n_act;
  const float den = sm_den;
  float num = 0.0f;
  for (int j = 0; j < n_act; ++j) {
    const int s = sm_act_s[j];
    const float w = sm_act_w[j];
    num = fmaf(ACC[(base_slot + s) * 128 + tid], w, num);
  }
  if constexpr (std::is_same_v<GT, float>) {
    OUT[int64_t(q_start) * stride_ot + int64_t(head) * stride_oh + tid] = num / den;
  } else {
    reduce_gate_q8_1_store(num / den, GATE + int64_t(q_start) * 3072, OUT16 + int64_t(q_start) * 3072,
                           QOUT + int64_t(q_start) * 864, head, tid);
  }
}

// GT as in inkling_flash_decode_reduce_rdna_kernel (float: OUT; a 16-bit type: the gate and the q8_1 in this launch).
template <typename SinkT, int S, int MAX_V, typename GT>
__global__ void __launch_bounds__(128)
inkling_flash_verify_reduce_rdna_kernel(
    const float* __restrict__ ML,
    const float* __restrict__ ACC,
    const int* __restrict__ QSL,
    const SinkT* __restrict__ SINK,
    float* __restrict__ OUT,
    int stride_sink_t, int stride_ot, int stride_oh,
    const GT* __restrict__ GATE, GT* __restrict__ OUT16, int32_t* __restrict__ QOUT) {
  static_assert(S > 1 && S <= 32, "wave-0 compacted reduce requires 2 <= S <= 32");
  __shared__ int sm_act_s[S];
  __shared__ float sm_act_w[S];
  __shared__ float sm_act_l[S];
  __shared__ float sm_den;
  __shared__ int sm_n_act;

  const int rw = blockIdx.x;
  const int req = rw / MAX_V;
  const int w = rw - req * MAX_V;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;

  const int q_start = QSL[req];
  const int q_len = QSL[req + 1] - q_start;
  if (w >= q_len) return;

  const int q_idx = q_start + w;
  const int64_t base_slot = (int64_t(rw) * 24 + head) * S;
  if (tid < 32) {
    const float sk = scalar_to_f32(SINK[int64_t(q_idx) * stride_sink_t + head]) * LOG2E;
    float mv = -3.402823466e+38f;
    float lv = 0.0f;
    if (tid < S) {
      mv = ML[2 * (base_slot + tid)];
      lv = ML[2 * (base_slot + tid) + 1];
    }
    float mx = mv;
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    const float big = fmaxf(sk, mx);
    const float wv = (tid < S && lv > 0.0f) ? exp2f(mv - big) : 0.0f;
    const bool active = (tid < S) && (wv > 0.0f);
    const unsigned active_mask = static_cast<unsigned>(__ballot(active));
    const int n_act = __popc(active_mask);
    if (active) {
      const int pos = __popc(active_mask & ((1u << tid) - 1u));
      sm_act_s[pos] = tid;
      sm_act_w[pos] = wv;
      sm_act_l[pos] = lv;
    }
    __syncwarp();
    if (tid == 0) {
      float den = exp2f(sk - big);
      for (int j = 0; j < n_act; ++j) {
        den = fmaf(sm_act_l[j], sm_act_w[j], den);
      }
      sm_den = den;
      sm_n_act = n_act;
    }
  }
  __syncthreads();

  const int n_act = sm_n_act;
  const float den = sm_den;
  float num = 0.0f;
  for (int j = 0; j < n_act; ++j) {
    const int s = sm_act_s[j];
    const float wt = sm_act_w[j];
    num = fmaf(ACC[(base_slot + s) * 128 + tid], wt, num);
  }
  if constexpr (std::is_same_v<GT, float>) {
    OUT[int64_t(q_idx) * stride_ot + int64_t(head) * stride_oh + tid] = num / den;
  } else {
    reduce_gate_q8_1_store(num / den, GATE + int64_t(q_idx) * 3072, OUT16 + int64_t(q_idx) * 3072,
                           QOUT + int64_t(q_idx) * 864, head, tid);
  }
}

template <typename CacheT>
int run_flash_decode_g3_rdna(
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
    float scale, int window, int E, void* stream_pointer,
    const void* GATE = nullptr, void* OUT16 = nullptr, void* QOUT = nullptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (requests < 1 || page_size != 16) return int(cudaErrorInvalidValue);
  if (splits == 1 || splits == 64) {
    if (GATE != nullptr) return int(cudaErrorInvalidValue);   // the gate rides in the split reduce
    return run_flash_decode_g3<CacheT>(
        Q, q_is_16, CACHE, BT, SEQ, QSL, REL, SINK, sink_is_16, BIAS,
        ML, ACC, OUT, requests, page_size, splits, stride_qt, stride_qh,
        stride_cb, stride_ch, stride_cn, stride_bt, stride_rel_t, stride_rel_h,
        stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
  }

  auto cp = reinterpret_cast<const CacheT*>(CACHE);
  auto bt = reinterpret_cast<const int*>(BT);
  auto sq = reinterpret_cast<const int*>(SEQ);
  auto ql = reinterpret_cast<const int*>(QSL);
  auto rl = reinterpret_cast<const float*>(REL);
  auto bs = reinterpret_cast<const float*>(BIAS);
  auto ml = reinterpret_cast<float*>(ML);
  auto ac = reinterpret_cast<float*>(ACC);
  auto op = reinterpret_cast<float*>(OUT);

#define LAUNCH_FD_RDNA(QT, ST, SVAL) do { \
    inkling_flash_decode_g3_kernel<QT, ST, CacheT, SVAL, 16><<<dim3(requests, 8, SVAL), dim3(128), 0, stream>>>( \
        reinterpret_cast<const QT*>(Q), cp, bt, sq, ql, rl, \
        reinterpret_cast<const ST*>(SINK), bs, ml, ac, op, \
        stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, \
        stride_bt, stride_rel_t, stride_rel_h, stride_sink_t, stride_ot, stride_oh, \
        scale, window, E); \
    int err = int(cudaGetLastError()); \
    if (err) return err; \
    if (GATE != nullptr) { \
      inkling_flash_decode_reduce_rdna_kernel<ST, SVAL, CacheT><<<dim3(requests, 24), dim3(128), 0, stream>>>( \
          ml, ac, ql, reinterpret_cast<const ST*>(SINK), op, \
          stride_sink_t, stride_ot, stride_oh, reinterpret_cast<const CacheT*>(GATE), \
          reinterpret_cast<CacheT*>(OUT16), reinterpret_cast<int32_t*>(QOUT)); \
    } else { \
      inkling_flash_decode_reduce_rdna_kernel<ST, SVAL, float><<<dim3(requests, 24), dim3(128), 0, stream>>>( \
          ml, ac, ql, reinterpret_cast<const ST*>(SINK), op, \
          stride_sink_t, stride_ot, stride_oh, nullptr, nullptr, nullptr); \
    } \
    return int(cudaGetLastError()); \
  } while (0)

#define DISPATCH_S_RDNA(QT, ST) \
  if (splits == 4) LAUNCH_FD_RDNA(QT, ST, 4); \
  if (splits == 8) LAUNCH_FD_RDNA(QT, ST, 8); \
  if (splits == 12) LAUNCH_FD_RDNA(QT, ST, 12); \
  if (splits == 16) LAUNCH_FD_RDNA(QT, ST, 16); \
  if (splits == 24) LAUNCH_FD_RDNA(QT, ST, 24); \
  if (splits == 32) LAUNCH_FD_RDNA(QT, ST, 32); \
  return int(cudaErrorInvalidValue);

  if (q_is_16) {
    if (sink_is_16) { DISPATCH_S_RDNA(CacheT, CacheT); }
    else { DISPATCH_S_RDNA(CacheT, float); }
  } else {
    if (sink_is_16) { DISPATCH_S_RDNA(float, CacheT); }
    else { DISPATCH_S_RDNA(float, float); }
  }
#undef DISPATCH_S_RDNA
#undef LAUNCH_FD_RDNA
}

template <typename CacheT>
int run_flash_quest_decode_g3_rdna(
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
  if (splits == 1) {
    return run_flash_quest_decode_g3<CacheT>(
        Q, q_is_16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_16, BIAS,
        ML, ACC, OUT, requests, page_size, splits, budget, stride_qt, stride_qh,
        stride_cb, stride_ch, stride_cn, stride_bt, stride_sel_r, stride_sel_h,
        stride_rel_t, stride_rel_h, stride_sink_t, stride_ot, stride_oh, scale, E, stream_pointer);
  }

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

#define LAUNCH_FQD_RDNA(QT, ST, SVAL) do { \
    inkling_flash_quest_decode_g3_kernel<QT, ST, CacheT, SVAL><<<dim3(requests, 8, SVAL), dim3(128), 0, stream>>>( \
        reinterpret_cast<const QT*>(Q), cp, bt, sp, sq, ql, rl, \
        reinterpret_cast<const ST*>(SINK), bs, ml, ac, op, \
        stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, \
        stride_bt, stride_sel_r, stride_sel_h, stride_rel_t, stride_rel_h, \
        stride_sink_t, stride_ot, stride_oh, scale, E, budget); \
    int err = int(cudaGetLastError()); \
    if (err) return err; \
    inkling_flash_decode_reduce_rdna_kernel<ST, SVAL, float><<<dim3(requests, 24), dim3(128), 0, stream>>>( \
        ml, ac, ql, reinterpret_cast<const ST*>(SINK), op, \
        stride_sink_t, stride_ot, stride_oh, nullptr, nullptr, nullptr); \
    return int(cudaGetLastError()); \
  } while (0)

#define DISPATCH_SQ_RDNA(QT, ST) \
  if (splits == 4) LAUNCH_FQD_RDNA(QT, ST, 4); \
  if (splits == 8) LAUNCH_FQD_RDNA(QT, ST, 8); \
  if (splits == 16) LAUNCH_FQD_RDNA(QT, ST, 16); \
  if (splits == 32) LAUNCH_FQD_RDNA(QT, ST, 32); \
  return int(cudaErrorInvalidValue);

  if (q_is_16) {
    if (sink_is_16) { DISPATCH_SQ_RDNA(CacheT, CacheT); }
    else { DISPATCH_SQ_RDNA(CacheT, float); }
  } else {
    if (sink_is_16) { DISPATCH_SQ_RDNA(float, CacheT); }
    else { DISPATCH_SQ_RDNA(float, float); }
  }
#undef DISPATCH_SQ_RDNA
#undef LAUNCH_FQD_RDNA
}

template <typename CacheT>
int run_flash_verify_g3_rdna(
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
    float scale, int window, int E, void* stream_pointer,
    const void* GATE = nullptr, void* OUT16 = nullptr, void* QOUT = nullptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (requests < 1 || page_size != 16 || max_v < 1 || max_v > 8) return int(cudaErrorInvalidValue);
  if (splits == 1) {
    if (GATE != nullptr) return int(cudaErrorInvalidValue);   // the gate rides in the split reduce
    return run_flash_verify_g3<CacheT>(
        Q, q_is_16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_16, BIAS,
        ML, ACC, OUT, requests, max_v, page_size, splits, is_quest, budget,
        stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, stride_bt,
        stride_sel_r, stride_sel_h, stride_rel_t, stride_rel_h,
        stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
  }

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

#define LAUNCH_FV_RDNA(QT, ST, SVAL, MV, IQ) do { \
    inkling_flash_verify_g3_kernel<QT, ST, CacheT, SVAL, MV, IQ><<<dim3(requests, 8, SVAL), dim3(MV * 32), 0, stream>>>( \
        reinterpret_cast<const QT*>(Q), cp, bt, sp, sq, ql, rl, \
        reinterpret_cast<const ST*>(SINK), bs, ml, ac, op, \
        stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, \
        stride_bt, stride_sel_r, stride_sel_h, stride_rel_t, stride_rel_h, \
        stride_sink_t, stride_ot, stride_oh, scale, window, E, budget); \
    int err = int(cudaGetLastError()); \
    if (err) return err; \
    if (GATE != nullptr) { \
      inkling_flash_verify_reduce_rdna_kernel<ST, SVAL, MV, CacheT><<<dim3(requests * MV, 24), dim3(128), 0, \
                                                                       stream>>>( \
          ml, ac, ql, reinterpret_cast<const ST*>(SINK), op, \
          stride_sink_t, stride_ot, stride_oh, reinterpret_cast<const CacheT*>(GATE), \
          reinterpret_cast<CacheT*>(OUT16), reinterpret_cast<int32_t*>(QOUT)); \
    } else { \
      inkling_flash_verify_reduce_rdna_kernel<ST, SVAL, MV, float><<<dim3(requests * MV, 24), dim3(128), 0, \
                                                                      stream>>>( \
          ml, ac, ql, reinterpret_cast<const ST*>(SINK), op, \
          stride_sink_t, stride_ot, stride_oh, nullptr, nullptr, nullptr); \
    } \
    return int(cudaGetLastError()); \
  } while (0)

#define DISPATCH_SV_RDNA(QT, ST, MV, IQ) \
  if (splits == 4) LAUNCH_FV_RDNA(QT, ST, 4, MV, IQ); \
  if (splits == 8) LAUNCH_FV_RDNA(QT, ST, 8, MV, IQ); \
  if (splits == 16) LAUNCH_FV_RDNA(QT, ST, 16, MV, IQ); \
  if (splits == 32) LAUNCH_FV_RDNA(QT, ST, 32, MV, IQ); \
  return int(cudaErrorInvalidValue);

#define DISPATCH_MV_RDNA(QT, ST, IQ) \
  if (max_v <= 4) { DISPATCH_SV_RDNA(QT, ST, 4, IQ); } \
  else { DISPATCH_SV_RDNA(QT, ST, 8, IQ); }

  if (is_quest) {
    if (q_is_16) {
      if (sink_is_16) { DISPATCH_MV_RDNA(CacheT, CacheT, true); }
      else { DISPATCH_MV_RDNA(CacheT, float, true); }
    } else {
      if (sink_is_16) { DISPATCH_MV_RDNA(float, CacheT, true); }
      else { DISPATCH_MV_RDNA(float, float, true); }
    }
  } else {
    if (q_is_16) {
      if (sink_is_16) { DISPATCH_MV_RDNA(CacheT, CacheT, false); }
      else { DISPATCH_MV_RDNA(CacheT, float, false); }
    } else {
      if (sink_is_16) { DISPATCH_MV_RDNA(float, CacheT, false); }
      else { DISPATCH_MV_RDNA(float, float, false); }
    }
  }
#undef DISPATCH_MV_RDNA
#undef DISPATCH_SV_RDNA
#undef LAUNCH_FV_RDNA
}


// ============================================================================
// Decode attention and the split reduce in one launch (S = 4 .. 32 splits)
// ============================================================================
// flash_decode_g3_body is inkling_flash_decode_g3_kernel's body as it stands (the block coordinates passed in).  Each
// (request, kv head) counts its finished splits on an agent-scope counter; the split that finishes last (it sets the
// counter back to 0 for the next launch) reduces the three query heads as inkling_flash_decode_reduce_rdna_kernel
// does, from the other splits' ML / ACC.  The same sums in the same order: the same bits, one launch fewer.
template <typename QT, typename SinkT, typename CacheT, int S, int PAGE>
__device__ __forceinline__ void
flash_decode_g3_body(int req, int kvh, int split,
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

// out of line: the attention loop keeps g3's register count
template <typename SinkT, int S>
__device__ __noinline__ void decode_reduce_rdna_head(const float* __restrict__ ML, const float* __restrict__ ACC,
                                                        int req, int head, int q_start,
                                                        const SinkT* __restrict__ SINK, float* __restrict__ OUT,
                                                        int stride_sink_t, int stride_ot, int stride_oh,
                                                        int* sm_act_s, float* sm_act_w, float* sm_act_l,
                                                        float* sm_den, int* sm_n_act) {
  const int tid = threadIdx.x;
  const int64_t base_slot = (int64_t(req) * 24 + head) * S;
  if (tid < 32) {
    const float sk = scalar_to_f32(SINK[int64_t(q_start) * stride_sink_t + head]) * LOG2E;
    float mv = -3.402823466e+38f;
    float lv = 0.0f;
    if (tid < S) {
      mv = ML[2 * (base_slot + tid)];
      lv = ML[2 * (base_slot + tid) + 1];
    }
    float mx = mv;
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    const float big = fmaxf(sk, mx);
    const float wv = (tid < S && lv > 0.0f) ? exp2f(mv - big) : 0.0f;
    const bool active = (tid < S) && (wv > 0.0f);
    const unsigned active_mask = static_cast<unsigned>(__ballot(active));
    const int n_act = __popc(active_mask);
    if (active) {
      const int pos = __popc(active_mask & ((1u << tid) - 1u));
      sm_act_s[pos] = tid;
      sm_act_w[pos] = wv;
      sm_act_l[pos] = lv;
    }
    __syncwarp();
    if (tid == 0) {
      float den = exp2f(sk - big);
      for (int j = 0; j < n_act; ++j) {
        den = fmaf(sm_act_l[j], sm_act_w[j], den);
      }
      *sm_den = den;
      *sm_n_act = n_act;
    }
  }
  __syncthreads();
  const int n_act = *sm_n_act;
  const float den = *sm_den;
  float num = 0.0f;
  for (int j = 0; j < n_act; ++j) {
    const int s = sm_act_s[j];
    const float w = sm_act_w[j];
    num = fmaf(ACC[(base_slot + s) * 128 + tid], w, num);
  }
  OUT[int64_t(q_start) * stride_ot + int64_t(head) * stride_oh + tid] = num / den;
  __syncthreads();  // the shared arrays serve the next head
}

template <typename QT, typename SinkT, typename CacheT, int S>
__global__ void __launch_bounds__(128)
inkling_flash_decode_g3_fused_rdna_kernel(
    const QT* __restrict__ Q, const CacheT* __restrict__ CACHE, const int* __restrict__ BT,
    const int* __restrict__ SEQ, const int* __restrict__ QSL, const float* __restrict__ REL,
    const SinkT* __restrict__ SINK, const float* __restrict__ BIAS, float* __restrict__ ML, float* __restrict__ ACC,
    float* __restrict__ OUT, int* __restrict__ DONE,
    int stride_qt, int stride_qh, int64_t stride_cb, int64_t stride_ch, int64_t stride_cn,
    int stride_bt, int stride_rel_t, int stride_rel_h, int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int window, int E) {
  static_assert(S > 1 && S <= 32, "the wave-0 compacted reduce needs 2 <= S <= 32");
  __shared__ int sm_act_s[S];
  __shared__ float sm_act_w[S];
  __shared__ float sm_act_l[S];
  __shared__ float sm_den;
  __shared__ int sm_n_act;
  __shared__ int sm_last;
  const int req = blockIdx.x, kvh = blockIdx.y, split = blockIdx.z;
  flash_decode_g3_body<QT, SinkT, CacheT, S, 16>(
      req, kvh, split, Q, CACHE, BT, SEQ, QSL, REL, SINK, BIAS, ML, ACC, OUT, stride_qt, stride_qh, stride_cb,
      stride_ch, stride_cn, stride_bt, stride_rel_t, stride_rel_h, stride_sink_t, stride_ot, stride_oh, scale,
      window, E);
  __threadfence();  // this split's ML / ACC at device scope before it is counted
  __syncthreads();
  int* done = DONE + req * 8 + kvh;
  if (threadIdx.x == 0) sm_last = atomicAdd(done, 1) == S - 1;
  __syncthreads();
  if (!sm_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");  // every split's ML / ACC, not this CU's cached lines
  if (threadIdx.x == 0) __hip_atomic_store(done, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  const int q_start = QSL[req];
  const int q_len = QSL[req + 1] - q_start;
  if (q_len <= 0) return;
#pragma unroll 1
  for (int g = 0; g < 3; ++g)
    decode_reduce_rdna_head<SinkT, S>(ML, ACC, req, kvh * 3 + g, q_start, SINK, OUT, stride_sink_t, stride_ot,
                                      stride_oh, sm_act_s, sm_act_w, sm_act_l, &sm_den, &sm_n_act);
}

template <typename CacheT>
int run_flash_decode_g3_fused_rdna(
    const void* Q, int q_is_16, const void* CACHE, const void* BT, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_16, const void* BIAS, void* ML, void* ACC, void* OUT, void* DONE,
    int requests, int page_size, int splits, int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn, int stride_bt, int stride_rel_t,
    int stride_rel_h, int stride_sink_t, int stride_ot, int stride_oh, float scale, int window, int E,
    void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (requests < 1 || page_size != 16 || DONE == nullptr) return int(cudaErrorInvalidValue);
  auto cp = reinterpret_cast<const CacheT*>(CACHE);
  auto bt = reinterpret_cast<const int*>(BT);
  auto sq = reinterpret_cast<const int*>(SEQ);
  auto ql = reinterpret_cast<const int*>(QSL);
  auto rl = reinterpret_cast<const float*>(REL);
  auto bs = reinterpret_cast<const float*>(BIAS);
  auto ml = reinterpret_cast<float*>(ML);
  auto ac = reinterpret_cast<float*>(ACC);
  auto op = reinterpret_cast<float*>(OUT);
  auto dn = reinterpret_cast<int*>(DONE);
#define LAUNCH_FDF_RDNA(QT, ST, SVAL) do { \
    inkling_flash_decode_g3_fused_rdna_kernel<QT, ST, CacheT, SVAL><<<dim3(requests, 8, SVAL), dim3(128), 0, stream>>>( \
        reinterpret_cast<const QT*>(Q), cp, bt, sq, ql, rl, reinterpret_cast<const ST*>(SINK), bs, ml, ac, op, dn, \
        stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, stride_bt, stride_rel_t, stride_rel_h, \
        stride_sink_t, stride_ot, stride_oh, scale, window, E); \
    return int(cudaGetLastError()); \
  } while (0)
#define DISPATCH_S_FDF(QT, ST) \
  if (splits == 4) LAUNCH_FDF_RDNA(QT, ST, 4); \
  if (splits == 8) LAUNCH_FDF_RDNA(QT, ST, 8); \
  if (splits == 16) LAUNCH_FDF_RDNA(QT, ST, 16); \
  if (splits == 32) LAUNCH_FDF_RDNA(QT, ST, 32); \
  return int(cudaErrorInvalidValue);
  if (q_is_16) {
    if (sink_is_16) { DISPATCH_S_FDF(CacheT, CacheT); }
    else { DISPATCH_S_FDF(CacheT, float); }
  } else {
    if (sink_is_16) { DISPATCH_S_FDF(float, CacheT); }
    else { DISPATCH_S_FDF(float, float); }
  }
#undef DISPATCH_S_FDF
#undef LAUNCH_FDF_RDNA
}

}  // namespace

extern "C" int inkling_flash_decode_g3_rdna(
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
  return run_flash_decode_g3_rdna<__nv_bfloat16>(
      Q, q_is_bf16, CACHE, BT, SEQ, QSL, REL, SINK, sink_is_bf16, BIAS,
      ML, ACC, OUT, requests, page_size, splits, stride_qt, stride_qh,
      stride_cb, stride_ch, stride_cn, stride_bt, stride_rel_t, stride_rel_h,
      stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
}

extern "C" int inkling_flash_decode_g3_rdna_f16(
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
  return run_flash_decode_g3_rdna<__half>(
      Q, q_is_f16, CACHE, BT, SEQ, QSL, REL, SINK, sink_is_f16, BIAS,
      ML, ACC, OUT, requests, page_size, splits, stride_qt, stride_qh,
      stride_cb, stride_ch, stride_cn, stride_bt, stride_rel_t, stride_rel_h,
      stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
}

// inkling_flash_decode_g3_rdna with the attention gate and the gated output's q8_1 in the split reduce (splits 4 ..
// 32): GATE [T, 3072] (16-bit, contiguous) in, OUT16 [T, 3072] and QOUT [T, 864] (int32) out; OUT is not written.
extern "C" int inkling_flash_decode_g3_gate_rdna(
    const void* Q, int q_is_bf16,
    const void* CACHE,
    const void* BT, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_bf16, const void* BIAS,
    void* ML, void* ACC, const void* GATE, void* OUT16, void* QOUT,
    int requests, int page_size, int splits,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_rel_t, int stride_rel_h,
    int stride_sink_t,
    float scale, int window, int E, void* stream_pointer) {
  if (GATE == nullptr || OUT16 == nullptr || QOUT == nullptr) return int(cudaErrorInvalidValue);
  return run_flash_decode_g3_rdna<__nv_bfloat16>(
      Q, q_is_bf16, CACHE, BT, SEQ, QSL, REL, SINK, sink_is_bf16, BIAS,
      ML, ACC, nullptr, requests, page_size, splits, stride_qt, stride_qh,
      stride_cb, stride_ch, stride_cn, stride_bt, stride_rel_t, stride_rel_h,
      stride_sink_t, 0, 0, scale, window, E, stream_pointer, GATE, OUT16, QOUT);
}

extern "C" int inkling_flash_decode_g3_gate_rdna_f16(
    const void* Q, int q_is_f16,
    const void* CACHE,
    const void* BT, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_f16, const void* BIAS,
    void* ML, void* ACC, const void* GATE, void* OUT16, void* QOUT,
    int requests, int page_size, int splits,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_rel_t, int stride_rel_h,
    int stride_sink_t,
    float scale, int window, int E, void* stream_pointer) {
  if (GATE == nullptr || OUT16 == nullptr || QOUT == nullptr) return int(cudaErrorInvalidValue);
  return run_flash_decode_g3_rdna<__half>(
      Q, q_is_f16, CACHE, BT, SEQ, QSL, REL, SINK, sink_is_f16, BIAS,
      ML, ACC, nullptr, requests, page_size, splits, stride_qt, stride_qh,
      stride_cb, stride_ch, stride_cn, stride_bt, stride_rel_t, stride_rel_h,
      stride_sink_t, 0, 0, scale, window, E, stream_pointer, GATE, OUT16, QOUT);
}

extern "C" int inkling_flash_quest_decode_g3_rdna(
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
  return run_flash_quest_decode_g3_rdna<__nv_bfloat16>(
      Q, q_is_bf16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_bf16, BIAS,
      ML, ACC, OUT, requests, page_size, splits, budget, stride_qt, stride_qh,
      stride_cb, stride_ch, stride_cn, stride_bt, stride_sel_r, stride_sel_h,
      stride_rel_t, stride_rel_h, stride_sink_t, stride_ot, stride_oh, scale, E, stream_pointer);
}

extern "C" int inkling_flash_quest_decode_g3_rdna_f16(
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
  return run_flash_quest_decode_g3_rdna<__half>(
      Q, q_is_f16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_f16, BIAS,
      ML, ACC, OUT, requests, page_size, splits, budget, stride_qt, stride_qh,
      stride_cb, stride_ch, stride_cn, stride_bt, stride_sel_r, stride_sel_h,
      stride_rel_t, stride_rel_h, stride_sink_t, stride_ot, stride_oh, scale, E, stream_pointer);
}

// inkling_flash_verify_g3_rdna with the attention gate and the gated output's q8_1 in the split reduce (as
// inkling_flash_decode_g3_gate_rdna): splits 4 .. 32.
extern "C" int inkling_flash_verify_g3_gate_rdna(
    const void* Q, int q_is_bf16,
    const void* CACHE,
    const void* BT, const void* SEL_PAGES, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_bf16, const void* BIAS,
    void* ML, void* ACC, const void* GATE, void* OUT16, void* QOUT,
    int requests, int max_v, int page_size, int splits, int is_quest, int budget,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_sel_r, int stride_sel_h,
    int stride_rel_t, int stride_rel_h,
    int stride_sink_t,
    float scale, int window, int E, void* stream_pointer) {
  if (GATE == nullptr || OUT16 == nullptr || QOUT == nullptr) return int(cudaErrorInvalidValue);
  return run_flash_verify_g3_rdna<__nv_bfloat16>(
      Q, q_is_bf16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_bf16, BIAS,
      ML, ACC, nullptr, requests, max_v, page_size, splits, is_quest, budget,
      stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, stride_bt,
      stride_sel_r, stride_sel_h, stride_rel_t, stride_rel_h,
      stride_sink_t, 0, 0, scale, window, E, stream_pointer, GATE, OUT16, QOUT);
}

extern "C" int inkling_flash_verify_g3_gate_rdna_f16(
    const void* Q, int q_is_f16,
    const void* CACHE,
    const void* BT, const void* SEL_PAGES, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_f16, const void* BIAS,
    void* ML, void* ACC, const void* GATE, void* OUT16, void* QOUT,
    int requests, int max_v, int page_size, int splits, int is_quest, int budget,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_sel_r, int stride_sel_h,
    int stride_rel_t, int stride_rel_h,
    int stride_sink_t,
    float scale, int window, int E, void* stream_pointer) {
  if (GATE == nullptr || OUT16 == nullptr || QOUT == nullptr) return int(cudaErrorInvalidValue);
  return run_flash_verify_g3_rdna<__half>(
      Q, q_is_f16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_f16, BIAS,
      ML, ACC, nullptr, requests, max_v, page_size, splits, is_quest, budget,
      stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, stride_bt,
      stride_sel_r, stride_sel_h, stride_rel_t, stride_rel_h,
      stride_sink_t, 0, 0, scale, window, E, stream_pointer, GATE, OUT16, QOUT);
}

extern "C" int inkling_flash_verify_g3_rdna(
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
  return run_flash_verify_g3_rdna<__nv_bfloat16>(
      Q, q_is_bf16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_bf16, BIAS,
      ML, ACC, OUT, requests, max_v, page_size, splits, is_quest, budget,
      stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, stride_bt,
      stride_sel_r, stride_sel_h, stride_rel_t, stride_rel_h,
      stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
}

extern "C" int inkling_flash_verify_g3_rdna_f16(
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
  return run_flash_verify_g3_rdna<__half>(
      Q, q_is_f16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_f16, BIAS,
      ML, ACC, OUT, requests, max_v, page_size, splits, is_quest, budget,
      stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, stride_bt,
      stride_sel_r, stride_sel_h, stride_rel_t, stride_rel_h,
      stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
}

// inkling_flash_decode_g3_rdna with the split reduce in the same launch (splits 4, 8, 16 or 32); DONE: int32
// [requests * 8], 0 before the first call (every call leaves it 0).
extern "C" int inkling_flash_decode_g3_fused_rdna(
    const void* Q, int q_is_bf16, const void* CACHE, const void* BT, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_bf16, const void* BIAS, void* ML, void* ACC, void* OUT,
    void* DONE, int requests, int page_size, int splits, int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn, int stride_bt, int stride_rel_t,
    int stride_rel_h, int stride_sink_t, int stride_ot, int stride_oh, float scale, int window, int E,
    void* stream_pointer) {
  return run_flash_decode_g3_fused_rdna<__nv_bfloat16>(
      Q, q_is_bf16, CACHE, BT, SEQ, QSL, REL, SINK, sink_is_bf16, BIAS, ML, ACC, OUT, DONE, requests, page_size,
      splits, stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, stride_bt, stride_rel_t, stride_rel_h,
      stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
}

extern "C" int inkling_flash_decode_g3_fused_rdna_f16(
    const void* Q, int q_is_f16, const void* CACHE, const void* BT, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_f16, const void* BIAS, void* ML, void* ACC, void* OUT,
    void* DONE, int requests, int page_size, int splits, int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn, int stride_bt, int stride_rel_t,
    int stride_rel_h, int stride_sink_t, int stride_ot, int stride_oh, float scale, int window, int E,
    void* stream_pointer) {
  return run_flash_decode_g3_fused_rdna<__half>(
      Q, q_is_f16, CACHE, BT, SEQ, QSL, REL, SINK, sink_is_f16, BIAS, ML, ACC, OUT, DONE, requests, page_size,
      splits, stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, stride_bt, stride_rel_t, stride_rel_h,
      stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
}

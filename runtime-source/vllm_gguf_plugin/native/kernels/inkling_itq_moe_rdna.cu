// SPDX-License-Identifier: Apache-2.0
// ITQ MoE kernels for AMD RDNA 3 GPUs (ROCm, gfx11).  This translation unit includes inkling_itq_moe_fast.cu
// unchanged, for its trellis decode helpers (its kernels are exported from this library as well), and adds:
//   1. itq_moe_wmma: prompts.  The routed experts' GEMM fused with the trellis decode: each decoded 16 x 16 weight
//      tile is a WMMA operand as it stands, so no expert is written out as int8 and read back.
//   2. itq_moe_gemv_rdna: decode.  The split-K GEMVs of inkling_itq_moe_fast.cu with the codebooks read from global
//      memory and one work item per group of waves, no loop: the same sums in the same order.  Also on a persistent
//      grid with both codebooks in shared memory (itq_moe_gemv_rdna_persist).
#include "inkling_itq_moe_fast.cu"

#if !defined(__HIP_PLATFORM_AMD__)
#error "inkling_itq_moe_rdna.cu is built with hipcc for AMD GPUs only"
#endif

#ifndef ITQ_WMMA_WAVES
#define ITQ_WMMA_WAVES 8  // waves of a workgroup: they share one staged codebook
#endif
#ifndef ITQ_WMMA_MT
#define ITQ_WMMA_MT 4     // 16-row tiles of routed rows per segment (134 VGPRs at 4; 238 at 8)
#endif

namespace {

// ============================================================================
// 1. Prompts: trellis decode + WMMA GEMM in one kernel
// ============================================================================
// A wave decodes two consecutive K tiles of one 16-row output block (lanes 0-15 and 16-31, as decode_row_words lays
// them out).  A lane then holds one weight row of 16 int8, which is a WMMA B column; the two half-waves exchange
// their tiles so that both are complete in every lane, the int8 become BF16 exactly, and
// v_wmma_f32_16x16x16_bf16 multiplies them into up to MT 16-row tiles of the expert's routed activations, K
// accumulated in order.  A workgroup: one segment (an expert and up to MT * 16 of its routed rows) x WAVES output
// blocks, the expert's codebook staged in shared memory once.
typedef __bf16 rdna_v16bf __attribute__((ext_vector_type(16)));
typedef float rdna_v8f __attribute__((ext_vector_type(8)));
typedef unsigned rdna_v8u __attribute__((ext_vector_type(8)));

__device__ __forceinline__ __bf16 i8_to_bf16(int v) {  // |v| <= 128 is exact in BF16: the truncation drops zeros
  return __builtin_bit_cast(__bf16, (unsigned short)(__builtin_bit_cast(unsigned, float(v)) >> 16));
}

__device__ __forceinline__ rdna_v16bf row_to_bf16(const int (&w)[4]) {
  rdna_v16bf b;
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int j = 0; j < 4; ++j) b[4 * k + j] = i8_to_bf16(int(int8_t(uint32_t(w[k]) >> (8 * j))));
  return b;
}

template <int BPS, int TB, int MT>
__device__ __forceinline__ void moe_wmma_body(const uint32_t* __restrict__ ebase, const int* __restrict__ table,
                                              float scale, const __hip_bfloat16* __restrict__ x, int stride_x,
                                              int x_div, const int* __restrict__ order, int start, int nrows,
                                              float* __restrict__ y, int m, int n, int rb) {
  constexpr int TW = fmt_words(BPS);
  const int lane = threadIdx.x & 31, r = lane & 15, half = lane >> 4, lane_base = lane & 16;
  const int ct = n >> 4;
  const __hip_bfloat16* xrow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int pos = mt * 16 + r;
    xrow[mt] = pos < nrows ? x + size_t(__ldg(order + start + pos) / x_div) * stride_x : nullptr;
  }
  rdna_v8f acc[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) acc[mt] = rdna_v8f{};
  for (int cb = 0; cb < ct; cb += 2) {
    const int tile = rb * ct + cb + half;
    const TileWords<BPS> t = load_tile_words<BPS>(ebase + size_t(tile) * TW, r, true);
    int wd[4], od[4];
    decode_row_words<BPS, TB>(t, r, lane_base, table, wd);
#pragma unroll
    for (int k = 0; k < 4; ++k) od[k] = __shfl_xor_sync(0xffffffffu, wd[k], 16);
    int lo[4], hi[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      lo[k] = half ? od[k] : wd[k];
      hi[k] = half ? wd[k] : od[k];
    }
    const rdna_v16bf b0 = row_to_bf16(lo), b1 = row_to_bf16(hi);  // the weight rows of tiles cb and cb + 1
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      if (mt * 16 >= nrows) break;
      rdna_v16bf a0 = {}, a1 = {};
      if (xrow[mt]) {  // 2 x 16 BF16 = 2 x 32 bytes; the launcher checks the 32-byte alignment of every row
        const rdna_v8u* p = reinterpret_cast<const rdna_v8u*>(xrow[mt] + cb * 16);
        a0 = __builtin_bit_cast(rdna_v16bf, p[0]);
        a1 = __builtin_bit_cast(rdna_v16bf, p[1]);
      }
      acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[mt]);
      acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc[mt]);
    }
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    if (mt * 16 >= nrows) break;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int pos = mt * 16 + 2 * v + half;
      if (pos < nrows) y[size_t(__ldg(order + start + pos)) * m + rb * 16 + r] = acc[mt][v] * scale;
    }
  }
}

template <int MT, int WAVES>
__global__ void __launch_bounds__(WAVES * 32)
itq_moe_wmma_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                    const int* __restrict__ fmt, const int* __restrict__ table4_g, const int* __restrict__ table2_g,
                    const float* __restrict__ wscale, const __hip_bfloat16* __restrict__ x, int stride_x, int x_div,
                    const int* __restrict__ order, const int* __restrict__ segs, float* __restrict__ y, int m, int n) {
  __shared__ int table[4096];
  const int e = segs[3 * blockIdx.x];
  if (e < 0) return;
  const int start = segs[3 * blockIdx.x + 1], nrows = segs[3 * blockIdx.x + 2];
  const int code = fmt[e];
  const bool v2 = fmt_v2(code);
  const int* tg = v2 ? table2_g : table4_g;
  if (code == 0 || nrows < 1 || tg == nullptr) return;  // not a trellis-coded expert: its rows are left to the caller
  const int entries = v2 ? 1024 : 4096;
  for (int i = threadIdx.x; i < entries; i += blockDim.x) table[i] = tg[i];
  __syncthreads();
  const int rb = blockIdx.y * WAVES + (threadIdx.x >> 5);
  if (rb >= (m >> 4)) return;
  const uint32_t* ew = words + woff[e];
  const float sc = wscale ? wscale[e] : 1.0f;
  switch (code) {
#define ITQ_WMMA_V4(B) \
  case B: moe_wmma_body<B, 12, MT>(ew, table, sc, x, stride_x, x_div, order, start, nrows, y, m, n, rb); break;
#define ITQ_WMMA_V2(B) \
  case B: moe_wmma_body<B, 10, MT>(ew, table, sc, x, stride_x, x_div, order, start, nrows, y, m, n, rb); break;
    ITQ_WMMA_V4(4) ITQ_WMMA_V4(5) ITQ_WMMA_V4(6) ITQ_WMMA_V4(7) ITQ_WMMA_V4(8) ITQ_WMMA_V4(9) ITQ_WMMA_V4(10)
    ITQ_WMMA_V4(11) ITQ_WMMA_V4(12)
    ITQ_WMMA_V2(35) ITQ_WMMA_V2(36) ITQ_WMMA_V2(37) ITQ_WMMA_V2(38) ITQ_WMMA_V2(39) ITQ_WMMA_V2(40)
#undef ITQ_WMMA_V4
#undef ITQ_WMMA_V2
    default: break;
  }
}


// Small-R specialization (MT = 1 -> 16 routed rows/segment, ~half the VGPRs) without 16 KB LDS codebook staging:
// reads the 16 KB codebook directly through RDNA 3's L0/L1/L2 caches via moe_wmma_body, eliminating per-CTA table
// copies and __syncthreads() while preserving exact WMMA math and K-accumulation order (bit-identical to <4, 8>).
template <int MT, int WAVES>
__global__ void __launch_bounds__(WAVES * 32)
itq_moe_wmma_nol_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                        const int* __restrict__ fmt, const int* __restrict__ table4_g,
                        const int* __restrict__ table2_g, const float* __restrict__ wscale,
                        const __hip_bfloat16* __restrict__ x, int stride_x, int x_div,
                        const int* __restrict__ order, const int* __restrict__ segs, float* __restrict__ y,
                        int m, int n) {
  const int e = segs[3 * blockIdx.x];
  if (e < 0) return;
  const int start = segs[3 * blockIdx.x + 1], nrows = segs[3 * blockIdx.x + 2];
  const int code = fmt[e];
  const bool v2 = fmt_v2(code);
  const int* tg = v2 ? table2_g : table4_g;
  if (code == 0 || nrows < 1 || tg == nullptr) return;
  const int rb = blockIdx.y * WAVES + (threadIdx.x >> 5);
  if (rb >= (m >> 4)) return;
  const uint32_t* ew = words + woff[e];
  const float sc = wscale ? wscale[e] : 1.0f;
  switch (code) {
#define ITQ_WMMA_V4(B) \
  case B: moe_wmma_body<B, 12, MT>(ew, tg, sc, x, stride_x, x_div, order, start, nrows, y, m, n, rb); break;
#define ITQ_WMMA_V2(B) \
  case B: moe_wmma_body<B, 10, MT>(ew, tg, sc, x, stride_x, x_div, order, start, nrows, y, m, n, rb); break;
    ITQ_WMMA_V4(4) ITQ_WMMA_V4(5) ITQ_WMMA_V4(6) ITQ_WMMA_V4(7) ITQ_WMMA_V4(8) ITQ_WMMA_V4(9) ITQ_WMMA_V4(10)
    ITQ_WMMA_V4(11) ITQ_WMMA_V4(12)
    ITQ_WMMA_V2(35) ITQ_WMMA_V2(36) ITQ_WMMA_V2(37) ITQ_WMMA_V2(38) ITQ_WMMA_V2(39) ITQ_WMMA_V2(40)
#undef ITQ_WMMA_V4
#undef ITQ_WMMA_V2
    default: break;
  }
}

// ============================================================================
// 2. Decode: split-K GEMV, codebooks in global memory
// ============================================================================
// A decoded token's routed rows are only rows * m / 16 work items (1,152 for one token's gate_up), each a chain of
// codebook lookups.  Staging the codebooks in shared memory (20 KB for every block) limits the waves a compute unit
// runs at once and costs more than the lookups it saves, and a grid capped at a few blocks per compute unit loops
// with barriers; here the lookups go through the caches and every work item has its own waves.  SK waves share a
// work item, each over a contiguous range of column-tile pairs (SK = 2 and 4: itq_moe_gemv_sk2 / sk4's ranges and
// reduction order; SK = 1: itq_moe_gemv_all_fast), so the results are those kernels' bits.
// Direct tile loads.  decode_row_words gathers the two or three tile words a lane's row needs from the lanes that
// loaded them (__shfl_sync, a ds_bpermute each on AMD GPUs, two to six a tile).  A tile is 32 to 160 bytes, the cache
// lines its half-wave reads anyway, so here every lane loads its own words straight from the tile; the one value the
// 8- and 4-bit formats take from lane r - 1 of the same 16-lane row moves through DPP (row_ror:1) instead.  The same
// words reach the same decode: the same bits.
template <int BPS>
struct RowWords {
  uint32_t v[3];
};

__device__ __forceinline__ uint32_t row_prev_lane(uint32_t x) {  // lane r of a 16-lane row gets lane (r + 15) & 15's x
  return uint32_t(__builtin_amdgcn_update_dpp(0, int(x), 0x121, 0xF, 0xF, false));
}

template <int BPS>
__device__ __forceinline__ RowWords<BPS> load_row_words(const uint32_t* __restrict__ tile, int r, bool valid) {
  constexpr int TW = fmt_words(BPS);
  RowWords<BPS> w;
  w.v[0] = w.v[1] = w.v[2] = 0u;
  if constexpr (!fmt_v2(BPS) && BPS == 8) {
    if (valid) w.v[0] = __ldg(tile + r);  // TW = 16
  } else if constexpr (!fmt_v2(BPS) && BPS == 4) {
    if (valid) w.v[0] = __ldg(tile + (r >> 1));  // TW = 8
  } else {
    const int wi = window_start<BPS>(r) >> 5;
    constexpr int NW = two_words<BPS>() ? 2 : 3;
#pragma unroll
    for (int j = 0; j < NW; ++j)
      if (valid) w.v[j] = __ldg(tile + (wi + j) % TW);
  }
  return w;
}

template <int BPS, int TB>
__device__ __forceinline__ void decode_row_words_direct(const RowWords<BPS>& rw, int r,
                                                        const int* __restrict__ table, int (&w)[4]) {
  if constexpr (!fmt_v2(BPS)) {
    uint32_t st[4];
    if constexpr (BPS == 8) {
      const uint32_t w0 = rw.v[0];
      const uint32_t prev = row_prev_lane(w0);
      st[0] = __funnelshift_r(prev, w0, 24) & 0xffffu;
      st[1] = w0 & 0xffffu;
      st[2] = (w0 >> 8) & 0xffffu;
      st[3] = (w0 >> 16) & 0xffffu;
    } else if constexpr (BPS == 4) {
      const uint32_t ww = rw.v[0];
      const uint32_t mine = (r & 1) ? (ww >> 16) : (ww & 0xffffu);
      const uint32_t prev = row_prev_lane(mine);
      const uint32_t win = (mine << 16) | prev;
      st[0] = (win >> 4) & 0xffffu;
      st[1] = (win >> 8) & 0xffffu;
      st[2] = (win >> 12) & 0xffffu;
      st[3] = win >> 16;
    } else {
      const int o = window_start<BPS>(r) & 31;
      const uint32_t x0 = __funnelshift_r(rw.v[0], rw.v[1], o);
      const uint32_t x1 = __funnelshift_r(rw.v[1], rw.v[2], o);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int s = k * BPS;
        const uint32_t win = s + 16 <= 32 ? x0 >> s : s >= 32 ? x1 >> (s - 32) : __funnelshift_r(x0, x1, s);
        st[k] = win & 0xffffu;
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = lut<TB>(table, st[k]);
  } else {
    constexpr int B = fmt_step_bits(BPS);
    const int o = window_start<BPS>(r) & 31;
    const uint32_t x0 = __funnelshift_r(rw.v[0], rw.v[1], o);
    const uint32_t x1 = __funnelshift_r(rw.v[1], rw.v[2], o);
    const uint32_t x2 = (7 * B + 16 > 64) ? __funnelshift_r(rw.v[2], 0u, o) : 0u;
    int e[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int s = k * B;
      const uint32_t win = s + 16 <= 32 ? x0 >> s
                         : s + 16 <= 64 ? (s >= 32 ? x1 >> (s - 32) : __funnelshift_r(x0, x1, s))
                         : s >= 64 ? x2 >> (s - 64) : __funnelshift_r(x1, x2, s - 32);
      e[k] = lut<TB>(table, win & 0xffffu);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = int(__byte_perm(uint32_t(e[2 * k]), uint32_t(e[2 * k + 1]), 0x5410));
  }
}

// gemv_slice_single with the direct tile loads: the same tiles, products and sums in the same order
template <int BPS, int TB, int PF>
__device__ __forceinline__ float gemv_slice_direct(const uint32_t* __restrict__ ebase, int rb, int ct,
                                                   int p_begin, int p_end, const int* __restrict__ table,
                                                   const int* __restrict__ xq, const float* __restrict__ xs,
                                                   int nb, int b, int lane) {
  constexpr int TW = fmt_words(BPS);
  const int r = lane & 15, half = lane >> 4;
  const uint32_t* rowtiles = ebase + size_t(rb) * ct * TW;
  float acc = 0.f;
  for (int q = p_begin; q < p_end; q += 2 * PF) {
    RowWords<BPS> wbuf[PF][2];
    int pidx[PF];
    bool valid[PF];
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      const int p = q + half + 2 * i;
      valid[i] = p < p_end;
      pidx[i] = valid[i] ? p : 0;
#pragma unroll
      for (int t = 0; t < 2; ++t)
        wbuf[i][t] = load_row_words<BPS>(rowtiles + size_t(2 * pidx[i] + t) * TW, r, valid[i]);
    }
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      int part = 0;
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        int w[4];
        decode_row_words_direct<BPS, TB>(wbuf[i][t], r, table, w);
        const int4 xv = __ldg(reinterpret_cast<const int4*>(xq) + (size_t(pidx[i]) * nb + b) * 2 + t);
        part = __dp4a(w[0], xv.x, part);
        part = __dp4a(w[1], xv.y, part);
        part = __dp4a(w[2], xv.z, part);
        part = __dp4a(w[3], xv.w, part);
      }
      if (valid[i]) acc += float(part) * __ldg(xs + size_t(pidx[i]) * nb + b);
    }
  }
  return acc;
}

__device__ __noinline__ float gemv_slice_rare_direct(int f, const uint32_t* __restrict__ ebase, int rb, int ct,
                                                     int p_begin, int p_end, const int* __restrict__ t4,
                                                     const int* __restrict__ t2, const int* __restrict__ xq,
                                                     const float* __restrict__ xs, int nb, int b, int lane) {
  switch (f) {
    case 10: return gemv_slice_direct<10, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 12: return gemv_slice_direct<12, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 35: return gemv_slice_direct<35, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 36: return gemv_slice_direct<36, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    default: return 0.f;
  }
}

template <int PF>
__device__ __forceinline__ float gemv_slice_fmt_direct(int f, const uint32_t* __restrict__ ebase, int rb, int ct,
                                                       int p_begin, int p_end, const int* __restrict__ t4,
                                                       const int* __restrict__ t2, const int* __restrict__ xq,
                                                       const float* __restrict__ xs, int nb, int b, int lane) {
  switch (f) {
    case 4:  return gemv_slice_direct<4, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 5:  return gemv_slice_direct<5, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 6:  return gemv_slice_direct<6, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 7:  return gemv_slice_direct<7, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 8:  return gemv_slice_direct<8, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 9:  return gemv_slice_direct<9, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 11: return gemv_slice_direct<11, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 37: return gemv_slice_direct<37, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 38: return gemv_slice_direct<38, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 39: return gemv_slice_direct<39, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 40: return gemv_slice_direct<40, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    default: return gemv_slice_rare_direct(f, ebase, rb, ct, p_begin, p_end, t4, t2, xq, xs, nb, b, lane);
  }
}

// Pair layout.  gemv_slice_direct gives each half-wave its own column-tile pairs (even ones to half 0, odd ones to
// half 1), so a wave reads two pairs a step, 4 tiles apart in memory.  Here a wave works on one pair: half 0 on its
// first tile, half 1 on the second, which lies right behind it; a row's two integer tile sums meet through one
// half-wave exchange and half 0 keeps the float sums, pairs at an even distance from p_begin in one accumulator and
// the others in a second: the two sums the half-waves of gemv_slice_direct keep.  The tile words of the next PF
// pairs are loaded before the current PF are decoded, so their memory round trip overlaps the decode.  The same
// products and sums in the same order: the same bits (the result on half 0; half 1 returns 0).
template <int BPS, int TB, int PF>
__device__ __forceinline__ float gemv_slice_pair(const uint32_t* __restrict__ ebase, int rb, int ct,
                                                 int p_begin, int p_end, const int* __restrict__ table,
                                                 const int* __restrict__ xq, const float* __restrict__ xs,
                                                 int nb, int b, int lane) {
  constexpr int TW = fmt_words(BPS);
  const int r = lane & 15, half = lane >> 4;
  const uint32_t* rowtiles = ebase + size_t(rb) * ct * TW;
  float acc0 = 0.f, acc1 = 0.f;
  RowWords<BPS> cur[PF], nxt[PF];
#pragma unroll
  for (int i = 0; i < PF; ++i) {
    const int p = p_begin + i;
    const bool ok = p < p_end;
    cur[i] = load_row_words<BPS>(rowtiles + size_t(2 * (ok ? p : 0) + half) * TW, r, ok);
  }
  for (int q = p_begin; q < p_end; q += PF) {
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      const int p = q + PF + i;
      const bool ok = p < p_end;
      nxt[i] = load_row_words<BPS>(rowtiles + size_t(2 * (ok ? p : 0) + half) * TW, r, ok);
    }
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      const int p = q + i;
      const bool ok = p < p_end;
      const int pi = ok ? p : 0;
      int w[4];
      decode_row_words_direct<BPS, TB>(cur[i], r, table, w);
      const int4 xv = __ldg(reinterpret_cast<const int4*>(xq) + (size_t(pi) * nb + b) * 2 + half);
      int part = 0;
      part = __dp4a(w[0], xv.x, part);
      part = __dp4a(w[1], xv.y, part);
      part = __dp4a(w[2], xv.z, part);
      part = __dp4a(w[3], xv.w, part);
      part += __shfl_xor_sync(0xffffffffu, part, 16);   // the row's sum over the pair's two tiles
      if (ok) {
        if ((p - p_begin) & 1) acc1 += float(part) * __ldg(xs + size_t(pi) * nb + b);
        else acc0 += float(part) * __ldg(xs + size_t(pi) * nb + b);
      }
    }
#pragma unroll
    for (int i = 0; i < PF; ++i) cur[i] = nxt[i];
  }
  return half == 0 ? acc0 + acc1 : 0.f;
}

template <int PF>
__device__ __forceinline__ float gemv_slice_fmt_pair(int f, const uint32_t* __restrict__ ebase, int rb, int ct,
                                                     int p_begin, int p_end, const int* __restrict__ t4,
                                                     const int* __restrict__ t2, const int* __restrict__ xq,
                                                     const float* __restrict__ xs, int nb, int b, int lane) {
  switch (f) {
    case 4:  return gemv_slice_pair<4, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 5:  return gemv_slice_pair<5, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 6:  return gemv_slice_pair<6, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 7:  return gemv_slice_pair<7, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 8:  return gemv_slice_pair<8, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 9:  return gemv_slice_pair<9, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 11: return gemv_slice_pair<11, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 37: return gemv_slice_pair<37, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 38: return gemv_slice_pair<38, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 39: return gemv_slice_pair<39, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 40: return gemv_slice_pair<40, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    default: return gemv_slice_rare_direct(f, ebase, rb, ct, p_begin, p_end, t4, t2, xq, xs, nb, b, lane);
  }
}

template <int PF>
__device__ __forceinline__ float gemv_slice_fmt(int f, const uint32_t* __restrict__ ebase, int rb, int ct,
                                                int p_begin, int p_end, const int* __restrict__ t4,
                                                const int* __restrict__ t2, const int* __restrict__ xq,
                                                const float* __restrict__ xs, int nb, int b, int lane) {
  switch (f) {
    case 4:  return gemv_slice_single<4, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 5:  return gemv_slice_single<5, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 6:  return gemv_slice_single<6, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 7:  return gemv_slice_single<7, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 8:  return gemv_slice_single<8, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 9:  return gemv_slice_single<9, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 11: return gemv_slice_single<11, 12, PF>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 37: return gemv_slice_single<37, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 38: return gemv_slice_single<38, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 39: return gemv_slice_single<39, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 40: return gemv_slice_single<40, 10, PF>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    default: return gemv_slice_rare(f, ebase, rb, ct, p_begin, p_end, t4, t2, xq, xs, nb, b, lane);
  }
}

// T2LDS: a workgroup with a V2 expert among its work items first copies the V2 codebook (1024 entries, 4 KB) into
// shared memory and looks its V2 steps up there (8 lookups a row word, twice V4's); V4 lookups stay in global memory.
// PAIR (with DIRECT and T2LDS): gemv_slice_pair's layout, PF pairs loaded ahead.  V2DIRECT (with T2LDS and without
// DIRECT): V2 experts through the direct loads and the shared-memory codebook, V4 experts through the shuffles.
template <int SK, int PF, bool DIRECT, bool T2LDS = false, bool PAIR = false, bool V2DIRECT = false>
__global__ void __launch_bounds__(128)
itq_moe_gemv_rdna_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                         const int* __restrict__ fmt, const float* __restrict__ wscale, const int* __restrict__ ids,
                         int rows, int act_div, const int* __restrict__ t4, const int* __restrict__ t2,
                         const int* __restrict__ xq, const float* __restrict__ xs, int nb, float* __restrict__ y,
                         int m, int n) {
  __shared__ float red[4 * 16];  // [wave][output row of the tile]
  __shared__ __align__(16) int sm_t2[T2LDS ? 1024 : 4];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int grp = warp / SK, ks = warp % SK;  // 4 / SK work items a block
  const int r = lane & 15, half = lane >> 4;
  const int rt = m >> 4, ct = n >> 4, pairs = ct >> 1;
  const int item = blockIdx.x * (4 / SK) + grp;
  int p_begin = 0, p_end = pairs;
  if constexpr (SK == 2) {
    const int chunk = (pairs + 1) >> 1;
    p_begin = ks * chunk;
    p_end = (ks == 0) ? (chunk < pairs ? chunk : pairs) : pairs;
  } else if constexpr (SK == 4) {
    const int chunk = (pairs + 3) >> 2;
    p_begin = ks * chunk;
    p_end = (ks == 3) ? pairs : min(pairs, p_begin + chunk);
  }
  float total = 0.f;
  int row = 0, rb = 0, e = -1, f = 0;
  if (item < rows * rt) {
    row = item / rt;
    rb = item - row * rt;
    e = __ldg(ids + row);
    if (e >= 0) f = __ldg(fmt + e);
  }
  bool v2_lds = false;
  if constexpr (T2LDS) {
    v2_lds = t2 != nullptr && __syncthreads_or(fmt_v2(f) ? 1 : 0);
    if (v2_lds) {
      for (int i = threadIdx.x * 4; i < 1024; i += 128 * 4)
        *reinterpret_cast<int4*>(sm_t2 + i) = __ldg(reinterpret_cast<const int4*>(t2 + i));
      __syncthreads();
    }
  }
  if (e >= 0 && f != 0 && p_begin < p_end) {
    float acc;
    if (PAIR && v2_lds)
      acc = gemv_slice_fmt_pair<PF>(f, words + __ldg(woff + e), rb, ct, p_begin, p_end, t4, sm_t2, xq, xs, nb,
                                    row / act_div, lane);
    else if (PAIR)
      acc = gemv_slice_fmt_pair<PF>(f, words + __ldg(woff + e), rb, ct, p_begin, p_end, t4, t2, xq, xs, nb,
                                    row / act_div, lane);
    else if (T2LDS && v2_lds && (DIRECT || V2DIRECT))
      acc = gemv_slice_fmt_direct<PF>(f, words + __ldg(woff + e), rb, ct, p_begin, p_end, t4, sm_t2, xq, xs, nb,
                                      row / act_div, lane);
    else if (T2LDS && v2_lds)
      acc = gemv_slice_fmt<PF>(f, words + __ldg(woff + e), rb, ct, p_begin, p_end, t4, sm_t2, xq, xs, nb,
                               row / act_div, lane);
    else if (DIRECT)
      acc = gemv_slice_fmt_direct<PF>(f, words + __ldg(woff + e), rb, ct, p_begin, p_end, t4, t2, xq, xs, nb,
                                      row / act_div, lane);
    else
      acc = gemv_slice_fmt<PF>(f, words + __ldg(woff + e), rb, ct, p_begin, p_end, t4, t2, xq, xs, nb,
                               row / act_div, lane);
    total = acc + __shfl_xor_sync(0xffffffffu, acc, 16);
  }
  const bool live = item < rows * rt && e >= 0 && f != 0;  // other rows of y are left as they are
  if constexpr (SK == 1) {
    if (half == 0 && live) y[size_t(row) * m + rb * 16 + r] = total * __ldg(wscale + e);
  } else {
    if (half == 0) red[warp * 16 + r] = total;
    __syncthreads();
    if (ks == 0 && half == 0 && live) {
      const int base = grp * SK * 16 + r;
      const float sum = SK == 2 ? red[base] + red[base + 16]
                                : (red[base] + red[base + 16]) + (red[base + 32] + red[base + 48]);
      y[size_t(row) * m + rb * 16 + r] = sum * __ldg(wscale + e);
    }
  }
}

// Persistent-grid decode GEMV with both codebooks in shared memory: 12 waves a workgroup, one or two workgroups a
// compute unit, each stages the V4 (16 KB) and V2 (4 KB) tables once and then loops over work items (12 / SK of them
// a pass), so the lookups are shared-memory loads instead of gathers through the L0 cache, and the tables are copied
// once per workgroup rather than once per work item.  The direct tile loads, the split-K ranges and the reduction
// order of itq_moe_gemv_rdna_kernel: the same bits.
template <int SK, int PF>
__global__ void __launch_bounds__(384)
itq_moe_gemv_rdna_persist_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                                 const int* __restrict__ fmt, const float* __restrict__ wscale,
                                 const int* __restrict__ ids, int rows, int act_div, const int* __restrict__ t4g,
                                 const int* __restrict__ t2g, const int* __restrict__ xq, const float* __restrict__ xs,
                                 int nb, float* __restrict__ y, int m, int n) {
  __shared__ __align__(16) int sm_t4[4096];
  __shared__ __align__(16) int sm_t2[1024];
  __shared__ float red[12 * 16];  // [wave][output row of the tile]
  if (t4g)
    for (int i = threadIdx.x * 4; i < 4096; i += 384 * 4)
      *reinterpret_cast<int4*>(sm_t4 + i) = __ldg(reinterpret_cast<const int4*>(t4g + i));
  if (t2g)
    for (int i = threadIdx.x * 4; i < 1024; i += 384 * 4)
      *reinterpret_cast<int4*>(sm_t2 + i) = __ldg(reinterpret_cast<const int4*>(t2g + i));
  __syncthreads();
  constexpr int GROUPS = 12 / SK;  // work items a pass
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int grp = warp / SK, ks = warp % SK;
  const int r = lane & 15, half = lane >> 4;
  const int rt = m >> 4, ct = n >> 4, pairs = ct >> 1;
  const int items = rows * rt;
  int p_begin = 0, p_end = pairs;
  if constexpr (SK == 2) {
    const int chunk = (pairs + 1) >> 1;
    p_begin = ks * chunk;
    p_end = (ks == 0) ? (chunk < pairs ? chunk : pairs) : pairs;
  } else if constexpr (SK == 4) {
    const int chunk = (pairs + 3) >> 2;
    p_begin = ks * chunk;
    p_end = (ks == 3) ? pairs : min(pairs, p_begin + chunk);
  }
  for (int base = blockIdx.x * GROUPS; base < items; base += gridDim.x * GROUPS) {
    const int item = base + grp;
    float total = 0.f;
    int row = 0, rb = 0, e = -1, f = 0;
    if (item < items) {
      row = item / rt;
      rb = item - row * rt;
      e = __ldg(ids + row);
      if (e >= 0) {
        f = __ldg(fmt + e);
        if (f != 0 && p_begin < p_end) {
          const float acc = gemv_slice_fmt_direct<PF>(f, words + __ldg(woff + e), rb, ct, p_begin, p_end, sm_t4,
                                                      sm_t2, xq, xs, nb, row / act_div, lane);
          total = acc + __shfl_xor_sync(0xffffffffu, acc, 16);
        }
      }
    }
    const bool live = item < items && e >= 0 && f != 0;
    if constexpr (SK == 1) {
      if (half == 0 && live) y[size_t(row) * m + rb * 16 + r] = total * __ldg(wscale + e);
    } else {
      if (half == 0) red[warp * 16 + r] = total;
      __syncthreads();
      if (ks == 0 && half == 0 && live) {
        const int b0 = grp * SK * 16 + r;
        const float sum = SK == 2 ? red[b0] + red[b0 + 16]
                                  : (red[b0] + red[b0 + 16]) + (red[b0 + 32] + red[b0 + 48]);
        y[size_t(row) * m + rb * 16 + r] = sum * __ldg(wscale + e);
      }
      __syncthreads();  // red is written again by the next pass
    }
  }
}

// Single-table 8-wave LDS decode GEMV: one routed row per blockIdx.y, so every work item in the workgroup shares
// one expert and one format.  Stages only the active codebook (16 KB for V4 via 4 uint4 loads/thread, or 4 KB for V2
// via 1 uint4 load/thread) in LDS (~16.5 KB total -> 3 workgroups / 24 waves per CU on gfx11), passing the __shared__
// pointer directly to gemv_slice_fmt so LUT lookups emit ds_load_b32 instead of contending with weights in L0$.
// Exact same split-K ranges and reduction order as itq_moe_gemv_rdna_kernel (bit-identical).
template <int SK, int PF>
__global__ void __launch_bounds__(256)
itq_moe_gemv_rdna_lds_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                             const int* __restrict__ fmt, const float* __restrict__ wscale, const int* __restrict__ ids,
                             int rows, int act_div, const int* __restrict__ t4, const int* __restrict__ t2,
                             const int* __restrict__ xq, const float* __restrict__ xs, int nb, float* __restrict__ y,
                             int m, int n) {
  alignas(16) __shared__ int sm_table[4096];
  __shared__ float red[8 * 16];  // [wave][output row of the tile]

  const int row = blockIdx.y;
  if (row >= rows) return;
  const int e = __ldg(ids + row);
  if (e < 0) return;
  const int f = __ldg(fmt + e);
  if (f == 0) return;
  const bool v2 = fmt_v2(f);
  const int* tg = v2 ? t2 : t4;
  if (tg == nullptr) return;

  const int tid = threadIdx.x;  // 0..255
  if (v2) {
    if ((reinterpret_cast<uintptr_t>(tg) & 15u) == 0u) {
      reinterpret_cast<uint4*>(sm_table)[tid] = reinterpret_cast<const uint4*>(tg)[tid];
    } else {
      for (int i = tid; i < 1024; i += 256) sm_table[i] = tg[i];
    }
  } else {
    if ((reinterpret_cast<uintptr_t>(tg) & 15u) == 0u) {
      const uint4* src = reinterpret_cast<const uint4*>(tg);
      uint4* dst = reinterpret_cast<uint4*>(sm_table);
      dst[tid] = src[tid];
      dst[tid + 256] = src[tid + 256];
      dst[tid + 512] = src[tid + 512];
      dst[tid + 768] = src[tid + 768];
    } else {
      for (int i = tid; i < 4096; i += 256) sm_table[i] = tg[i];
    }
  }
  __syncthreads();

  const int lane = tid & 31, warp = tid >> 5;
  const int grp = warp / SK, ks = warp % SK;  // 8 / SK row-tiles per workgroup
  const int r = lane & 15, half = lane >> 4;
  const int rt = m >> 4, ct = n >> 4, pairs = ct >> 1;
  const int rb = blockIdx.x * (8 / SK) + grp;

  int p_begin = 0, p_end = pairs;
  if constexpr (SK == 2) {
    const int chunk = (pairs + 1) >> 1;
    p_begin = ks * chunk;
    p_end = (ks == 0) ? (chunk < pairs ? chunk : pairs) : pairs;
  } else if constexpr (SK == 4) {
    const int chunk = (pairs + 3) >> 2;
    p_begin = ks * chunk;
    p_end = (ks == 3) ? pairs : min(pairs, p_begin + chunk);
  }

  float total = 0.f;
  if (rb < rt && p_begin < p_end) {
    const float acc = gemv_slice_fmt<PF>(f, words + __ldg(woff + e), rb, ct, p_begin, p_end, sm_table, sm_table, xq,
                                         xs, nb, row / act_div, lane);
    total = acc + __shfl_xor_sync(0xffffffffu, acc, 16);
  }
  if constexpr (SK == 1) {
    if (half == 0 && rb < rt) y[size_t(row) * m + rb * 16 + r] = total * __ldg(wscale + e);
  } else {
    if (half == 0) red[warp * 16 + r] = total;
    __syncthreads();
    if (ks == 0 && half == 0 && rb < rt) {
      const int base = grp * SK * 16 + r;
      const float sum = SK == 2 ? red[base] + red[base + 16]
                                : (red[base] + red[base + 16]) + (red[base + 32] + red[base + 48]);
      y[size_t(row) * m + rb * 16 + r] = sum * __ldg(wscale + e);
    }
  }
}

}  // namespace

// y [rows, m] float32 = wscale[e] * W_e x' for the routed rows (ids: the row's expert, negative: none), x' = the
// stage's quantized input (xq int8 [nb, n], xs float32 scales), input row = routed row / act_div.  split_k: waves per
// work item (1, 2 or 4).  direct: the tile words loaded by every lane itself (1; 2: and the V2 codebook in shared
// memory, default prefetch; 4 / 5: that in gemv_slice_pair's layout, 4 / 2 pairs loaded ahead) or gathered through
// cross-lane shuffles (0; 3: and the V2 codebook in shared memory; 6: V4 experts so, V2 experts as 2); prefetch: column-tile pairs a wave loads ahead (1, 2 or 4; 0: 4 for one wave on n >= 2304, else 2;
// direct only).  All give the same bits.
extern "C" int itq_moe_gemv_rdna(const void* words, const void* woff, const void* fmt, const void* wscale,
                                 const void* ids, int rows, int act_div, const void* table4, const void* table2,
                                 const void* xq, const void* xs, int nb, void* y, int m, int n, int split_k,
                                 int direct, int prefetch, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (m % 16 || n % 32 || rows < 1 || act_div < 1 || nb < 1 || (!table4 && !table2) ||
      (split_k != 1 && split_k != 2 && split_k != 4) || (prefetch != 0 && prefetch != 1 && prefetch != 2 &&
                                                         prefetch != 4))
    return int(cudaErrorInvalidValue);
  if (prefetch == 0) prefetch = (split_k == 1 && n >= 2304) ? 4 : 2;
  const int items = rows * (m >> 4);
  const int per_block = 4 / split_k;
  const dim3 grid((items + per_block - 1) / per_block);
#define ITQ_GEMV_RDNA_LAUNCH(SK, PF, D, ...)                                                                      \
  itq_moe_gemv_rdna_kernel<SK, PF, D, ##__VA_ARGS__><<<grid, 128, 0, stream>>>(                                   \
      reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),                         \
      reinterpret_cast<const int*>(fmt), reinterpret_cast<const float*>(wscale), reinterpret_cast<const int*>(ids), \
      rows, act_div, reinterpret_cast<const int*>(table4), reinterpret_cast<const int*>(table2),                  \
      reinterpret_cast<const int*>(xq), reinterpret_cast<const float*>(xs), nb, reinterpret_cast<float*>(y), m, n)
  if (direct == 2) {   // direct tile loads with the V2 codebook in shared memory
    if (split_k == 4) {
      ITQ_GEMV_RDNA_LAUNCH(4, 2, true, true);
    } else if (split_k == 2) {
      ITQ_GEMV_RDNA_LAUNCH(2, 2, true, true);
    } else if (n >= 2304) {
      ITQ_GEMV_RDNA_LAUNCH(1, 4, true, true);
    } else {
      ITQ_GEMV_RDNA_LAUNCH(1, 2, true, true);
    }
  } else if (direct == 4 || direct == 5) {   // the pair layout, 4 (direct 4) or 2 (direct 5) pairs loaded ahead
    switch (split_k * 10 + (direct == 4 ? 4 : 2)) {
      case 44: ITQ_GEMV_RDNA_LAUNCH(4, 4, true, true, true); break;
      case 42: ITQ_GEMV_RDNA_LAUNCH(4, 2, true, true, true); break;
      case 24: ITQ_GEMV_RDNA_LAUNCH(2, 4, true, true, true); break;
      case 22: ITQ_GEMV_RDNA_LAUNCH(2, 2, true, true, true); break;
      case 14: ITQ_GEMV_RDNA_LAUNCH(1, 4, true, true, true); break;
      default: ITQ_GEMV_RDNA_LAUNCH(1, 2, true, true, true); break;
    }
  } else if (direct == 6) {   // V4 experts through shuffles, V2 experts direct with the codebook in shared memory
    if (split_k == 4) {
      ITQ_GEMV_RDNA_LAUNCH(4, 2, false, true, false, true);
    } else if (split_k == 2) {
      ITQ_GEMV_RDNA_LAUNCH(2, 2, false, true, false, true);
    } else if (n >= 2304) {
      ITQ_GEMV_RDNA_LAUNCH(1, 4, false, true, false, true);
    } else {
      ITQ_GEMV_RDNA_LAUNCH(1, 2, false, true, false, true);
    }
  } else if (direct == 3) {   // tile words gathered through shuffles, the V2 codebook in shared memory
    if (split_k == 4) {
      ITQ_GEMV_RDNA_LAUNCH(4, 2, false, true);
    } else if (split_k == 2) {
      ITQ_GEMV_RDNA_LAUNCH(2, 2, false, true);
    } else if (n >= 2304) {
      ITQ_GEMV_RDNA_LAUNCH(1, 4, false, true);
    } else {
      ITQ_GEMV_RDNA_LAUNCH(1, 2, false, true);
    }
  } else if (!direct) {
    if (split_k == 4) {
      ITQ_GEMV_RDNA_LAUNCH(4, 2, false);
    } else if (split_k == 2) {
      ITQ_GEMV_RDNA_LAUNCH(2, 2, false);
    } else if (n >= 2304) {
      ITQ_GEMV_RDNA_LAUNCH(1, 4, false);
    } else {
      ITQ_GEMV_RDNA_LAUNCH(1, 2, false);
    }
  } else {
    switch (split_k * 10 + prefetch) {
      case 41: ITQ_GEMV_RDNA_LAUNCH(4, 1, true); break;
      case 42: ITQ_GEMV_RDNA_LAUNCH(4, 2, true); break;
      case 44: ITQ_GEMV_RDNA_LAUNCH(4, 4, true); break;
      case 21: ITQ_GEMV_RDNA_LAUNCH(2, 1, true); break;
      case 22: ITQ_GEMV_RDNA_LAUNCH(2, 2, true); break;
      case 24: ITQ_GEMV_RDNA_LAUNCH(2, 4, true); break;
      case 11: ITQ_GEMV_RDNA_LAUNCH(1, 1, true); break;
      case 12: ITQ_GEMV_RDNA_LAUNCH(1, 2, true); break;
      default: ITQ_GEMV_RDNA_LAUNCH(1, 4, true); break;
    }
  }
#undef ITQ_GEMV_RDNA_LAUNCH
  return int(cudaGetLastError());
}

extern "C" int itq_moe_gemv_rdna_lds(const void* words, const void* woff, const void* fmt, const void* wscale,
                                     const void* ids, int rows, int act_div, const void* table4, const void* table2,
                                     const void* xq, const void* xs, int nb, void* y, int m, int n, int split_k,
                                     int direct, int prefetch, void* stream_pointer) {
  if (rows > 65535) {
    return itq_moe_gemv_rdna(words, woff, fmt, wscale, ids, rows, act_div, table4, table2, xq, xs, nb, y, m, n,
                             split_k, direct, prefetch, stream_pointer);
  }
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (m % 16 || n % 32 || rows < 1 || act_div < 1 || nb < 1 || (!table4 && !table2) ||
      (split_k != 1 && split_k != 2 && split_k != 4))
    return int(cudaErrorInvalidValue);
  const int rt = m >> 4;
  const int per_block = 8 / split_k;
  const dim3 grid((rt + per_block - 1) / per_block, rows);
#define ITQ_GEMV_RDNA_LDS_LAUNCH(SK, PF)                                                                            itq_moe_gemv_rdna_lds_kernel<SK, PF><<<grid, 256, 0, stream>>>(                                                       reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),                               reinterpret_cast<const int*>(fmt), reinterpret_cast<const float*>(wscale), reinterpret_cast<const int*>(ids),       rows, act_div, reinterpret_cast<const int*>(table4), reinterpret_cast<const int*>(table2),                        reinterpret_cast<const int*>(xq), reinterpret_cast<const float*>(xs), nb, reinterpret_cast<float*>(y), m, n)
  if (split_k == 4) {
    ITQ_GEMV_RDNA_LDS_LAUNCH(4, 2);
  } else if (split_k == 2) {
    ITQ_GEMV_RDNA_LDS_LAUNCH(2, 2);
  } else if (n >= 2304) {
    ITQ_GEMV_RDNA_LDS_LAUNCH(1, 4);
  } else {
    ITQ_GEMV_RDNA_LDS_LAUNCH(1, 2);
  }
#undef ITQ_GEMV_RDNA_LDS_LAUNCH
  return int(cudaGetLastError());
}

// itq_moe_gemv_rdna on a persistent grid (itq_moe_gemv_rdna_persist_kernel): wg_per_cu workgroups (1 or 2) a compute
// unit at most, fewer when the work items run out; the same arguments and bits as itq_moe_gemv_rdna.
extern "C" int itq_moe_gemv_rdna_persist(const void* words, const void* woff, const void* fmt, const void* wscale,
                                         const void* ids, int rows, int act_div, const void* table4,
                                         const void* table2, const void* xq, const void* xs, int nb, void* y, int m,
                                         int n, int split_k, int prefetch, int wg_per_cu, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (m % 16 || n % 32 || rows < 1 || act_div < 1 || nb < 1 || (!table4 && !table2) ||
      (split_k != 1 && split_k != 2 && split_k != 4) || (prefetch != 0 && prefetch != 1 && prefetch != 2 &&
                                                         prefetch != 4) || wg_per_cu < 1 || wg_per_cu > 4)
    return int(cudaErrorInvalidValue);
  static int cus[64] = {0};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  if (cus[dev] == 0) {
    int c = 0;
    cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev);
    cus[dev] = c > 0 ? c : 96;
  }
  if (prefetch == 0) prefetch = (split_k == 1 && n >= 2304) ? 4 : 2;
  const int groups = 12 / split_k;
  const int items = rows * (m >> 4);
  const int need = (items + groups - 1) / groups;
  const dim3 grid(need < cus[dev] * wg_per_cu ? need : cus[dev] * wg_per_cu);
#define ITQ_GEMV_PERSIST_LAUNCH(SK, PF)                                                                             \
  itq_moe_gemv_rdna_persist_kernel<SK, PF><<<grid, 384, 0, stream>>>(                                              \
      reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),                           \
      reinterpret_cast<const int*>(fmt), reinterpret_cast<const float*>(wscale), reinterpret_cast<const int*>(ids),   \
      rows, act_div, reinterpret_cast<const int*>(table4), reinterpret_cast<const int*>(table2),                    \
      reinterpret_cast<const int*>(xq), reinterpret_cast<const float*>(xs), nb, reinterpret_cast<float*>(y), m, n)
  switch (split_k * 10 + prefetch) {
    case 41: ITQ_GEMV_PERSIST_LAUNCH(4, 1); break;
    case 42: ITQ_GEMV_PERSIST_LAUNCH(4, 2); break;
    case 44: ITQ_GEMV_PERSIST_LAUNCH(4, 4); break;
    case 21: ITQ_GEMV_PERSIST_LAUNCH(2, 1); break;
    case 22: ITQ_GEMV_PERSIST_LAUNCH(2, 2); break;
    case 24: ITQ_GEMV_PERSIST_LAUNCH(2, 4); break;
    case 11: ITQ_GEMV_PERSIST_LAUNCH(1, 1); break;
    case 12: ITQ_GEMV_PERSIST_LAUNCH(1, 2); break;
    default: ITQ_GEMV_PERSIST_LAUNCH(1, 4); break;
  }
#undef ITQ_GEMV_PERSIST_LAUNCH
  return int(cudaGetLastError());
}

// Rows of routed activations per segment, as this library was built.
extern "C" int itq_moe_wmma_segment_rows() { return ITQ_WMMA_MT * 16; }

// y [rows, m] float32 = wscale[e] * x[row / x_div] W_e^T for the routed rows of trellis-coded experts, grouped by
// expert: order (int32: routed row indices sorted by expert), segs (int32 [nseg, 3]: expert or -1, first position in
// order, rows <= itq_moe_wmma_segment_rows()).  x: BF16 [*, n] with a row stride of stride_x elements.
extern "C" int itq_moe_wmma(const void* words, const void* woff, const void* fmt, const void* table4,
                            const void* table2, const void* wscale, const void* x, int stride_x, int x_div,
                            const void* order, const void* segs, int nseg, void* y, int m, int n,
                            void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  constexpr int MT = ITQ_WMMA_MT, WAVES = ITQ_WMMA_WAVES;
  if (m % 16 || n % 32 || nseg < 1 || x_div < 1 || stride_x % 16 || reinterpret_cast<uintptr_t>(x) % 32 ||
      (!table4 && !table2))
    return int(cudaErrorInvalidValue);
  itq_moe_wmma_kernel<MT, WAVES><<<dim3(nseg, (m / 16 + WAVES - 1) / WAVES), WAVES * 32, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),
      reinterpret_cast<const int*>(fmt), reinterpret_cast<const int*>(table4), reinterpret_cast<const int*>(table2),
      reinterpret_cast<const float*>(wscale), reinterpret_cast<const __hip_bfloat16*>(x), stride_x, x_div,
      reinterpret_cast<const int*>(order), reinterpret_cast<const int*>(segs), reinterpret_cast<float*>(y), m, n);
  return int(cudaGetLastError());
}

// Rows of routed activations per segment for the small-R no-LDS specialization.
extern "C" int itq_moe_wmma_small_segment_rows() { return 16; }

extern "C" int itq_moe_wmma_small(const void* words, const void* woff, const void* fmt, const void* table4,
                                  const void* table2, const void* wscale, const void* x, int stride_x, int x_div,
                                  const void* order, const void* segs, int nseg, void* y, int m, int n,
                                  void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  constexpr int MT = 1, WAVES = 4;
  if (m % 16 || n % 32 || nseg < 1 || x_div < 1 || stride_x % 16 || reinterpret_cast<uintptr_t>(x) % 32 ||
      (!table4 && !table2))
    return int(cudaErrorInvalidValue);
  itq_moe_wmma_nol_kernel<MT, WAVES><<<dim3(nseg, (m / 16 + WAVES - 1) / WAVES), WAVES * 32, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),
      reinterpret_cast<const int*>(fmt), reinterpret_cast<const int*>(table4), reinterpret_cast<const int*>(table2),
      reinterpret_cast<const float*>(wscale), reinterpret_cast<const __hip_bfloat16*>(x), stride_x, x_div,
      reinterpret_cast<const int*>(order), reinterpret_cast<const int*>(segs), reinterpret_cast<float*>(y), m, n);
  return int(cudaGetLastError());
}

// SPDX-License-Identifier: Apache-2.0
// The expert compensators' one-launch kernel (K12) for Qwen4's MoE block on AMD RDNA GPUs (ROCm, gfx11).  This
// translation unit includes inkling_comp.cu unchanged (its kernels are exported from this library as well) and adds
// comp_fused_shexp_rdna_kernel: comp_fused_kernel for one token with
//   - the hidden state read as BF16 (the model's tensor; widened exactly, as its .float() copy), and
//   - Qwen4's MoE block output in the last stage: the compensated routed output y + c is not stored as float32 but
//     rounded to BF16 and added to the shared expert's output times the sigmoid of its gate, with the BF16 roundings
//     of the tensor ops it replaces (out.to(bfloat16), torch.sigmoid(gate) * shared, the in-place add).
// The two stages, their sums and the barrier are comp_fused_kernel's text: the same bits as K12 followed by those ops,
// one copy and one launch fewer a layer.
#include "inkling_comp.cu"

#if !defined(__HIP_PLATFORM_AMD__)
#error "inkling_comp_rdna.cu is built with hipcc for AMD GPUs only"
#endif

namespace {

__device__ __forceinline__ float shexp_bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template <int TB>
__global__ void __launch_bounds__(256)
comp_fused_shexp_rdna_kernel(const __nv_bfloat16* __restrict__ h, long long hs, const float* __restrict__ y,
                             long long ys, const __nv_bfloat16* __restrict__ w1,
                             const __nv_bfloat16* __restrict__ w2, int r_all, int r, int rp, int poff, float* z,
                             int T, int D, unsigned int* barrier, const __nv_bfloat16* __restrict__ gate,
                             long long gs, const __nv_bfloat16* __restrict__ shared, long long shs,
                             __nv_bfloat16* __restrict__ out16) {
  static_assert(TB == 1, "one token a block: the hidden state is read as BF16 from its row");
  extern __shared__ __align__(16) float sm[];              // TB x D (h rows, TB > 1), then TB x (r + rp) (z rows)
  constexpr int TG = TB < 4 ? TB : 4;
  pdl_wait();
  const int R = r + rp;
  const int t0 = blockIdx.y * TB, tn = min(TB, T - t0);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int chunks = D >> 3;
  const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
  // ---- stage 1 (the code of comp_in_kernel<TB, 1>) ----
  if constexpr (TB > 1) {
    const int quads = D >> 2;
    for (int c0 = threadIdx.x; c0 < quads; c0 += 3 * blockDim.x) {
      float4 v[TB][3];
#pragma unroll
      for (int t = 0; t < TB; ++t)
#pragma unroll
        for (int u = 0; u < 3; ++u) {
          const int c4 = c0 + u * blockDim.x;
          v[t][u] = (t < tn && c4 < quads) ? __ldg(reinterpret_cast<const float4*>(h + size_t(t0 + t) * hs) + c4) : zero4;
        }
#pragma unroll
      for (int t = 0; t < TB; ++t)
#pragma unroll
        for (int u = 0; u < 3; ++u) {
          const int c4 = c0 + u * blockDim.x;
          if (c4 < quads) reinterpret_cast<float4*>(sm + size_t(t) * D)[c4] = v[t][u];
        }
    }
    __syncthreads();
  }
  {
    const int jj = blockIdx.x * 8 + warp;
    if (jj < R) {                                          // uniform over the warp
      const int row = jj + (jj >= r ? poff : 0);
      const __nv_bfloat16* wr = w1 + size_t(row) * D;
      float acc[TB][4];
#pragma unroll
      for (int t = 0; t < TB; ++t)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[t][k] = 0.f;
      for (int c = lane; c < chunks; c += 32 * CW) {
        uint4 wv[CW];
#pragma unroll
        for (int u = 0; u < CW; ++u) {
          const int cc = c + 32 * u;
          wv[u] = cc < chunks ? __ldg(reinterpret_cast<const uint4*>(wr + (size_t(cc) << 3))) : make_uint4(0, 0, 0, 0);
        }
        if constexpr (TB == 1) {
          float4 lo[CW][1], hi[CW][1];
          const uint4* hp = reinterpret_cast<const uint4*>(h + size_t(t0) * hs);   // 8 BF16 values a chunk
#pragma unroll
          for (int u = 0; u < CW; ++u) {
            const int cc = c + 32 * u;
            float hv[8];
            bf16x8(cc < chunks ? __ldg(hp + cc) : make_uint4(0, 0, 0, 0), hv);        // widened exactly
            lo[u][0] = make_float4(hv[0], hv[1], hv[2], hv[3]);
            hi[u][0] = make_float4(hv[4], hv[5], hv[6], hv[7]);
          }
#pragma unroll
          for (int u = 0; u < CW; ++u) fma_chunk<1>(wv[u], lo[u], hi[u], acc);
        } else {
#pragma unroll
          for (int u = 0; u < CW; ++u) {
            const int cc = c + 32 * u;
            if (cc < chunks) {
              float4 lo[TB], hi[TB];
#pragma unroll
              for (int t = 0; t < TB; ++t) {
                const float4* hp = reinterpret_cast<const float4*>(sm + size_t(t) * D + (size_t(cc) << 3));
                lo[t] = hp[0];
                hi[t] = hp[1];
              }
              fma_chunk<TB>(wv[u], lo, hi, acc);
            }
          }
        }
      }
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        float s = (acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3]);
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0 && t < tn) z[size_t(t0 + t) * R + jj] = jj < r ? s / (1.0f + expf(-s)) : s;
      }
    }
  }
  // ---- stage 2's loads that do not depend on z: this thread's output column and tokens ----
  const int i = blockIdx.x * 128 + (threadIdx.x & 127);
  const int ts = (threadIdx.x >> 7) * 4;                  // first token of the thread, within the block
  const bool act = i < D && ts < tn;
  const __nv_bfloat16* row = w2 + size_t(act ? i : 0) * r_all;
  const __nv_bfloat16* prow = row + r + poff;
  const int sc = r >> 3, pc = rp >> 3;
  float yv[TG];
  uint4 pv[PW], wv0[SW];
#pragma unroll
  for (int t = 0; t < TG; ++t) yv[t] = (act && ts + t < tn) ? __ldg(y + size_t(t0 + ts + t) * ys + i) : 0.f;
#pragma unroll
  for (int u = 0; u < PW; ++u)
    pv[u] = (act && u < pc) ? __ldg(reinterpret_cast<const uint4*>(prow + 8 * u)) : make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int u = 0; u < SW; ++u)
    wv0[u] = (act && u < sc) ? __ldg(reinterpret_cast<const uint4*>(row + 8 * u)) : make_uint4(0, 0, 0, 0);
  // the epilogue's inputs: the shared expert's gate (torch.sigmoid on BF16) and this thread's shared-expert output
  const size_t tok = size_t(t0 + ts);
  const float sg = act ? shexp_bf16r(1.0f / (1.0f + expf(-__bfloat162float(gate[tok * gs])))) : 0.f;
  const float shv = act ? __bfloat162float(shared[tok * shs + i]) : 0.f;
  // ---- barrier: every block has written its z rows ----
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int n = gridDim.x * gridDim.y;
    const unsigned int add = (blockIdx.x + blockIdx.y == 0) ? 0x80000000u - (n - 1u) : 1u;
    const unsigned int old = atomicAdd(barrier, add);
    while ((((old ^ *reinterpret_cast<volatile unsigned int*>(barrier)) & 0x80000000u) == 0u)) {}
    __threadfence();
  }
  __syncthreads();
  // ---- stage 2 (the code of comp_out_kernel<TG>): the block's z rows into shared memory, then the dots ----
  {
    const int quads = (TB * R) >> 2, valid = (tn * R) >> 2;
    const float4* zg = reinterpret_cast<const float4*>(z + size_t(t0) * R);
    for (int c0 = threadIdx.x; c0 < quads; c0 += 4 * blockDim.x) {
      float4 v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c4 = c0 + u * blockDim.x;
        v[u] = c4 < valid ? zg[c4] : zero4;                // plain loads: z was written by other blocks of this grid
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c4 = c0 + u * blockDim.x;
        if (c4 < quads) reinterpret_cast<float4*>(sm)[c4] = v[u];
      }
    }
  }
  __syncthreads();
  if (!act) return;
  const float* zs = sm + size_t(ts) * R;
  float as[TG][4], ap[TG][4];
#pragma unroll
  for (int t = 0; t < TG; ++t)
#pragma unroll
    for (int k = 0; k < 4; ++k) { as[t][k] = 0.f; ap[t][k] = 0.f; }
#pragma unroll
  for (int u = 0; u < SW; ++u)
    if (u < sc) dot_chunk<TG>(wv0[u], zs, R, 8 * u, as);
  for (int c = SW; c < sc; c += SW) {                      // ranks above 128
    uint4 wv[SW];
#pragma unroll
    for (int u = 0; u < SW; ++u)
      wv[u] = c + u < sc ? __ldg(reinterpret_cast<const uint4*>(row + 8 * (c + u))) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int u = 0; u < SW; ++u)
      if (c + u < sc) dot_chunk<TG>(wv[u], zs, R, 8 * (c + u), as);
  }
#pragma unroll
  for (int u = 0; u < PW; ++u)
    if (u < pc) dot_chunk<TG>(pv[u], zs, R, r + 8 * u, ap);
  for (int c = PW; c < pc; ++c)                            // pass ranks above 32
    dot_chunk<TG>(__ldg(reinterpret_cast<const uint4*>(prow + 8 * c)), zs, R, r + 8 * c, ap);
#pragma unroll
  for (int t = 0; t < TG; ++t)
    if (ts + t < tn) {
      const float routed = yv[t] +
          (((as[t][0] + as[t][1]) + (as[t][2] + as[t][3])) + ((ap[t][0] + ap[t][1]) + (ap[t][2] + ap[t][3])));
      // Qwen4's MoE output: bf16(bf16(routed) + bf16(bf16(sigmoid(gate)) * shared))
      const float m = shexp_bf16r(sg * shv);
      out16[tok * D + i] = __float2bfloat16_rn(shexp_bf16r(routed) + m);
    }
}

}  // namespace

// inkling_comp_fused for T = 1 with h [1, D] BF16 (16-byte aligned) and, in place of out, the MoE block's output:
// gate [1, 1] and shared [1, D] BF16 in, out16 [1, D] BF16.  -1 when the grid does not fit (the caller then runs the
// compensator and the epilogue as before).
extern "C" int inkling_comp_fused_shexp_rdna(const void* h, long long h_stride, const void* y, long long y_stride,
                                             const void* w1, const void* w2, int r_all, int r, int rp, int poff,
                                             void* z, int T, int D, void* barrier, int max_blocks, const void* gate,
                                             long long gate_stride, const void* shared, long long shared_stride,
                                             void* out16, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T != 1 || D < 8 || D % 8 || D > 4096 || r < 0 || rp < 0 || r + rp < 1 || r % 8 || rp % 8 || r_all % 8
      || r + poff + rp > r_all || r + rp > 1024 || r + rp > D || (h_stride % 8) || !aligned16(h) || !aligned16(w1)
      || !aligned16(w2) || !aligned16(z) || !barrier || !gate || !shared || !out16)
    return -1;
  const int R = r + rp;
  const size_t smem = sizeof(float) * size_t(R);
  const int gx = std::max((R + 7) / 8, (D + 127) / 128);
  const int cap = max_blocks > 0 ? max_blocks : 1 << 30;
  if (gx > std::min(sm_count(), cap)) return -1;          // every block must be resident at the barrier
  auto kern = comp_fused_shexp_rdna_kernel<1>;
  static int configured = 0;
  if (configured < int(smem)) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    configured = int(smem);
  }
  return launch_k(kern, dim3(gx, 1), dim3(256), smem, stream, reinterpret_cast<const __nv_bfloat16*>(h), h_stride,
                  reinterpret_cast<const float*>(y), y_stride, reinterpret_cast<const __nv_bfloat16*>(w1),
                  reinterpret_cast<const __nv_bfloat16*>(w2), r_all, r, rp, poff, reinterpret_cast<float*>(z), T, D,
                  reinterpret_cast<unsigned int*>(barrier), reinterpret_cast<const __nv_bfloat16*>(gate),
                  gate_stride, reinterpret_cast<const __nv_bfloat16*>(shared), shared_stride,
                  reinterpret_cast<__nv_bfloat16*>(out16));
}

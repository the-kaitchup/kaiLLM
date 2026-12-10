// SPDX-License-Identifier: Apache-2.0
// Fast CUDA kernels for GGML IQ MoE stages:
//   IQ1_S (19), IQ2_S (22), IQ3_XXS (18), IQ4_NL (20)
//
// Features:
//   1. Lossless load-time SoA repacking: exact same byte count, 256B-aligned
//      half + uint4 planes for coalesced LDG.E.128 loads.
//   2. Bit-exact BF16 dot8/dot4 arithmetic matching the Triton IQ kernels
//      (iq1_s / iq2_s / iq3_xxs) via native __hfma2 / __hadd2.
//   3. Decode GEMV (R <= 512): branchless 1-launch warp-split-K GEMV.
//   4. Fused Grouped Prefill for IQ1_S / IQ2_S / IQ3_XXS (TM=16, TN=128):
//      Zero workspace, zero gather/scatter, zero host sync, 16x weight reuse.
//   5. IQ4_NL prefill: coalesced BF16 dequant + torch._grouped_mm.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// Register-only IQ4_NL signed codebook lookup via prmt.b32 (zero memory / zero replay)
__device__ __forceinline__ float iq4nl_val_f(uint32_t nib) {
#if defined(__HIP_PLATFORM_AMD__)   // the same 16 signed bytes, selected with shifts (prmt.b32 is NVIDIA PTX)
    const uint64_t table = nib < 8 ? 0xf6eaddcfbfad9881ull : 0x7159453526190d01ull;
    return (float)(int8_t)(table >> ((nib & 7) * 8));
#else
    int32_t res;
    asm volatile(
        "{\n\t"
        ".reg .b32 ix, lo, hi, val;\n\t"
        ".reg .pred p;\n\t"
        "and.b32 ix, %1, 7;\n\t"
        "prmt.b32 lo, 0xbfad9881, 0xf6eaddcf, ix;\n\t"
        "prmt.b32 hi, 0x26190d01, 0x71594535, ix;\n\t"
        "setp.lt.u32 p, %1, 8;\n\t"
        "selp.b32 val, lo, hi, p;\n\t"
        "cvt.s32.s8 %0, val;\n\t"
        "}"
        : "=r"(res)
        : "r"(nib));
    return (float)res;
#endif
}

__device__ __forceinline__ half load_unaligned_half(const uint8_t* p) {
    uint16_t v = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return *reinterpret_cast<const half*>(&v);
}

__device__ __forceinline__ uint4 load_unaligned_u4(const uint8_t* p) {
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t* q = p + i * 4;
        w[i] = (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ __nv_bfloat16 bf16_neg_if(__nv_bfloat16 v, bool neg) {
    uint16_t bits = __bfloat16_as_ushort(v);
    if (neg) bits ^= 0x8000u;
    return __ushort_as_bfloat16(bits);
}

__device__ __forceinline__ __nv_bfloat162 make_bf2(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __halves2bfloat162(a, b);
}

// Bit-exact match to iq_gate.dot8_bf16 / SM120 Triton iq1_s & iq2_s reduction
__device__ __forceinline__ float dot8_bf16_exact(
    __nv_bfloat162 x01, __nv_bfloat162 x23, __nv_bfloat162 x45, __nv_bfloat162 x67,
    __nv_bfloat162 w01, __nv_bfloat162 w23, __nv_bfloat162 w45, __nv_bfloat162 w67)
{
    __nv_bfloat162 hi01 = __hmul2(x45, w45);
    __nv_bfloat162 hi23 = __hmul2(x67, w67);
    __nv_bfloat162 p01 = __hfma2(x01, w01, hi01);
    __nv_bfloat162 p23 = __hfma2(x23, w23, hi23);
    __nv_bfloat162 q = __hadd2(p01, p23);
    return __bfloat162float(__hadd(q.x, q.y));
}

// Bit-exact match to iq_gate.dot4_bf16 / SM120 Triton iq3_xxs reduction
__device__ __forceinline__ float dot4_bf16_exact(
    __nv_bfloat162 x01, __nv_bfloat162 x23,
    __nv_bfloat162 w01, __nv_bfloat162 w23)
{
    __nv_bfloat162 p = __hfma2(x01, w01, __hmul2(x23, w23));
    return __bfloat162float(__hadd(p.x, p.y));
}

__device__ __forceinline__ float dot8_bf16_u4(
    uint4 xv, __nv_bfloat162 w01, __nv_bfloat162 w23, __nv_bfloat162 w45, __nv_bfloat162 w67)
{
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    return dot8_bf16_exact(xp[0], xp[1], xp[2], xp[3], w01, w23, w45, w67);
}

__device__ __forceinline__ float dot4x2_bf16_u4(
    uint4 xv, __nv_bfloat162 w01, __nv_bfloat162 w23, __nv_bfloat162 w45, __nv_bfloat162 w67)
{
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    return dot4_bf16_exact(xp[0], xp[1], w01, w23) + dot4_bf16_exact(xp[2], xp[3], w45, w67);
}

// Fast 3-way bfloat16 select (sel in {0,1,2}) using uint32 bit ops
__device__ __forceinline__ __nv_bfloat16 sel3_bf16(uint32_t sel, uint16_t u0, uint16_t u1, uint16_t u2) {
    uint16_t r = (sel == 0u) ? u0 : ((sel == 1u) ? u1 : u2);
    return __ushort_as_bfloat16(r);
}

// ============================================================================
// 1. Lossless Load-Time Repacking Kernels
// ============================================================================

template <int BLOCK_BYTES, int NUM_U4>
__global__ void repack_iq_kernel(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ packed,
    int E, int N, int K_blocks)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int kb = blockIdx.y;
    int e = blockIdx.z;
    if (n >= N) return;

    const int64_t row_bytes = (int64_t)K_blocks * BLOCK_BYTES;
    const uint8_t* src = raw + ((int64_t)e * N + n) * row_bytes + (int64_t)kb * BLOCK_BYTES;

    uint8_t* dst_base = packed + ((int64_t)e * K_blocks + kb) * ((int64_t)BLOCK_BYTES * N);
    reinterpret_cast<half*>(dst_base)[n] = load_unaligned_half(src);

    #pragma unroll
    for (int p = 0; p < NUM_U4; ++p) {
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_base + (int64_t)(2 + p * 16) * N);
        dst_u4[n] = load_unaligned_u4(src + 2 + p * 16);
    }
}

// ============================================================================
// 2. Decode GEMV Kernels (all R <= 512, bit-exact BF16 dot8/dot4 for IQ1/2/3)
//    Grid: (N / 32, R), Block: NW * 32
// ============================================================================

template <int NW>
__global__ void iq1s_moe_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint16_t* __restrict__ lut_u16,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int act_div)
{
    __shared__ uint16_t s_lut[2048];           // 4 KB
    __shared__ __nv_bfloat162 s_x[NW][128];    // 1.5 KB (256 bf16 = 128 bf16x2 per warp)
    __shared__ float s_red[NW][32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < 256; i += NW * 32) {
        reinterpret_cast<uint4*>(s_lut)[i] = reinterpret_cast<const uint4*>(lut_u16)[i];
    }
    __syncthreads();

    const int r = blockIdx.y;
    const int e = ids[r];
    const int tok = r / act_div;
    const int n = blockIdx.x * 32 + lane;
    const int K_sb = K >> 8;
    const int64_t sb_stride = (int64_t)50 * N;
    const uint8_t* exp_base = packed + (int64_t)e * K_sb * sb_stride;
    const __nv_bfloat16* x_base = x + (int64_t)tok * K;

    float acc = 0.0f;

    for (int sb = warp; sb < K_sb; sb += NW) {
        // 256 bf16 = 512B = 32 x uint4 -> 1 uint4 per lane!
        reinterpret_cast<uint4*>(s_x[warp])[lane] = reinterpret_cast<const uint4*>(x_base + sb * 256)[lane];
        __syncwarp();

        const uint8_t* sb_ptr = exp_base + (int64_t)sb * sb_stride;
        const __nv_bfloat16 d_bf = __float2bfloat16_rn(__half2float(reinterpret_cast<const half*>(sb_ptr)[n]));
        const uint4 qs0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)2 * N)[n];
        const uint4 qs1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)18 * N)[n];
        const uint4 qh4 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)34 * N)[n];

        const uint16_t* qh_arr = reinterpret_cast<const uint16_t*>(&qh4);
        const uint32_t qs_w[8] = {qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w};

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qhv = qh_arr[ib];
            const __nv_bfloat16 s_fac = __float2bfloat16_rn((float)(2 * ((qhv >> 12) & 7u) + 1));
            const __nv_bfloat16 sc = __hmul(__hmul(d_bf, s_fac), __float2bfloat16_rn(0.125f));
            const int delta = (qhv & 0x8000u) ? -9 : -7;
            const __nv_bfloat16 b0 = __hmul(__float2bfloat16_rn((float)(delta)), sc);
            const __nv_bfloat16 b1 = __hmul(__float2bfloat16_rn((float)(8 + delta)), sc);
            const __nv_bfloat16 b2 = __hmul(__float2bfloat16_rn((float)(16 + delta)), sc);
            const uint32_t qbytes = qs_w[ib];

            #pragma unroll
            for (int il = 0; il < 4; ++il) {
                const uint32_t code = ((qbytes >> (8 * il)) & 0xFFu) | (((qhv >> (3 * il)) & 7u) << 8);
                const uint32_t g16 = s_lut[code];
                __nv_bfloat16 w[8];
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    uint32_t sel = (g16 >> (2 * c)) & 3u;
                    w[c] = (sel == 0u) ? b0 : ((sel == 1u) ? b1 : b2);
                }
                const uint4 xv = reinterpret_cast<const uint4*>(s_x[warp])[ib * 4 + il];
                acc += dot8_bf16_u4(
                    xv, make_bf2(w[0], w[1]), make_bf2(w[2], w[3]),
                    make_bf2(w[4], w[5]), make_bf2(w[6], w[7]));
            }
        }
    }

    s_red[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
        float sum = s_red[0][lane];
        #pragma unroll
        for (int w = 1; w < NW; ++w) sum += s_red[w][lane];
        out[(int64_t)r * N + n] = __float2bfloat16_rn(sum);
    }
}

template <int NW>
__global__ void iq2s_moe_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint64_t* __restrict__ lut_u64,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int act_div)
{
    __shared__ uint64_t s_lut[1024];           // 8 KB
    __shared__ __nv_bfloat162 s_x[NW][128];    // 1.5 KB
    __shared__ float s_red[NW][32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < 512; i += NW * 32) {
        reinterpret_cast<uint4*>(s_lut)[i] = reinterpret_cast<const uint4*>(lut_u64)[i];
    }
    __syncthreads();

    const int r = blockIdx.y;
    const int e = ids[r];
    const int tok = r / act_div;
    const int n = blockIdx.x * 32 + lane;
    const int K_sb = K >> 8;
    const int64_t sb_stride = (int64_t)82 * N;
    const uint8_t* exp_base = packed + (int64_t)e * K_sb * sb_stride;
    const __nv_bfloat16* x_base = x + (int64_t)tok * K;

    float acc = 0.0f;

    for (int sb = warp; sb < K_sb; sb += NW) {
        reinterpret_cast<uint4*>(s_x[warp])[lane] = reinterpret_cast<const uint4*>(x_base + sb * 256)[lane];
        __syncwarp();

        const uint8_t* sb_ptr = exp_base + (int64_t)sb * sb_stride;
        const __nv_bfloat16 d_bf = __float2bfloat16_rn(__half2float(reinterpret_cast<const half*>(sb_ptr)[n]));
        const uint4 qs0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)2 * N)[n];
        const uint4 qs1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)18 * N)[n];
        const uint4 sg0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)34 * N)[n];
        const uint4 sg1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)50 * N)[n];
        const uint4 qhsc = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)66 * N)[n];

        const uint32_t qs_w[8] = {qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w};
        const uint32_t sg_w[8] = {sg0.x, sg0.y, sg0.z, sg0.w, sg1.x, sg1.y, sg1.z, sg1.w};
        const uint8_t* qh_b = reinterpret_cast<const uint8_t*>(&qhsc.x);
        const uint8_t* sc_b = reinterpret_cast<const uint8_t*>(&qhsc.z);

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qhv = qh_b[ib];
            const uint32_t scv = sc_b[ib];
            const uint32_t qw = qs_w[ib];
            const uint32_t sw = sg_w[ib];

            #pragma unroll
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const uint32_t nib = (half_idx == 0) ? (scv & 15u) : (scv >> 4);
                const __nv_bfloat16 ds = __hmul(d_bf, __float2bfloat16_rn(((float)nib + 0.5f) * 0.25f));
                const __nv_bfloat162 ds2 = __bfloat162bfloat162(ds);

                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int il = half_idx * 2 + h;
                    const uint32_t idx = ((qw >> (8 * il)) & 0xFFu) | ((qhv << (8 - 2 * il)) & 0x300u);
                    const uint32_t sign_byte = (sw >> (8 * il)) & 0xFFu;
                    const uint64_t grid8 = s_lut[idx];
                    const uint32_t glo = (uint32_t)(grid8 & 0xFFFFFFFFull);
                    const uint32_t ghi = (uint32_t)(grid8 >> 32);

                    __nv_bfloat16 m[8];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        m[c]     = bf16_neg_if(__float2bfloat16_rn((float)((glo >> (8 * c)) & 0xFFu)), (sign_byte & (1u << c)) != 0);
                        m[c + 4] = bf16_neg_if(__float2bfloat16_rn((float)((ghi >> (8 * c)) & 0xFFu)), (sign_byte & (1u << (c + 4))) != 0);
                    }
                    const __nv_bfloat162* xp = s_x[warp] + ib * 16 + il * 4;
                    acc += dot8_bf16_exact(
                        xp[0], xp[1], xp[2], xp[3],
                        __hmul2(make_bf2(m[0], m[1]), ds2),
                        __hmul2(make_bf2(m[2], m[3]), ds2),
                        __hmul2(make_bf2(m[4], m[5]), ds2),
                        __hmul2(make_bf2(m[6], m[7]), ds2));
                }
            }
        }
    }

    s_red[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
        float sum = s_red[0][lane];
        #pragma unroll
        for (int w = 1; w < NW; ++w) sum += s_red[w][lane];
        out[(int64_t)r * N + n] = __float2bfloat16_rn(sum);
    }
}

template <int NW>
__global__ void iq3xxs_moe_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint32_t* __restrict__ lut_u32,
    const uint8_t* __restrict__ ksigns,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int act_div)
{
    __shared__ uint32_t s_lut[256];
    __shared__ uint8_t s_signs[128];
    __shared__ __nv_bfloat162 s_x[NW][128];
    __shared__ float s_red[NW][32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < 64; i += NW * 32) {
        reinterpret_cast<uint4*>(s_lut)[i] = reinterpret_cast<const uint4*>(lut_u32)[i];
    }
    if (tid < 8) {
        reinterpret_cast<uint4*>(s_signs)[tid] = reinterpret_cast<const uint4*>(ksigns)[tid];
    }
    __syncthreads();

    const int r = blockIdx.y;
    const int e = ids[r];
    const int tok = r / act_div;
    const int n = blockIdx.x * 32 + lane;
    const int K_sb = K >> 8;
    const int64_t sb_stride = (int64_t)98 * N;
    const uint8_t* exp_base = packed + (int64_t)e * K_sb * sb_stride;
    const __nv_bfloat16* x_base = x + (int64_t)tok * K;

    float acc = 0.0f;

    for (int sb = warp; sb < K_sb; sb += NW) {
        reinterpret_cast<uint4*>(s_x[warp])[lane] = reinterpret_cast<const uint4*>(x_base + sb * 256)[lane];
        __syncwarp();

        const uint8_t* sb_ptr = exp_base + (int64_t)sb * sb_stride;
        const __nv_bfloat16 d_bf = __float2bfloat16_rn(__half2float(reinterpret_cast<const half*>(sb_ptr)[n]));
        const uint4 qs0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)2 * N)[n];
        const uint4 qs1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)18 * N)[n];
        const uint4 qs2 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)34 * N)[n];
        const uint4 qs3 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)50 * N)[n];
        const uint4 ct0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)66 * N)[n];
        const uint4 ct1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)82 * N)[n];

        const uint32_t qs_w[16] = {
            qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w,
            qs2.x, qs2.y, qs2.z, qs2.w, qs3.x, qs3.y, qs3.z, qs3.w
        };
        const uint32_t ct_w[8] = {ct0.x, ct0.y, ct0.z, ct0.w, ct1.x, ct1.y, ct1.z, ct1.w};

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t ctrl = ct_w[ib];
            const __nv_bfloat16 ds = __hmul(d_bf, __float2bfloat16_rn(((float)(ctrl >> 28) + 0.5f) * 0.5f));
            const __nv_bfloat162 ds2 = __bfloat162bfloat162(ds);
            const uint32_t qlo = qs_w[ib * 2 + 0];
            const uint32_t qhi = qs_w[ib * 2 + 1];

            #pragma unroll
            for (int il = 0; il < 4; ++il) {
                const uint32_t sign_byte = s_signs[(ctrl >> (7 * il)) & 127u];
                const uint32_t qpair = (il < 2) ? (qlo >> (16 * il)) : (qhi >> (16 * (il - 2)));
                const uint32_t g0 = s_lut[qpair & 0xFFu];
                const uint32_t g1 = s_lut[(qpair >> 8) & 0xFFu];

                __nv_bfloat16 m[8];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    m[c]     = bf16_neg_if(__float2bfloat16_rn((float)((g0 >> (8 * c)) & 0xFFu)), (sign_byte & (1u << c)) != 0);
                    m[c + 4] = bf16_neg_if(__float2bfloat16_rn((float)((g1 >> (8 * c)) & 0xFFu)), (sign_byte & (1u << (c + 4))) != 0);
                }
                const __nv_bfloat162* xp = s_x[warp] + ib * 16 + il * 4;
                acc += dot4_bf16_exact(xp[0], xp[1], __hmul2(make_bf2(m[0], m[1]), ds2), __hmul2(make_bf2(m[2], m[3]), ds2));
                acc += dot4_bf16_exact(xp[2], xp[3], __hmul2(make_bf2(m[4], m[5]), ds2), __hmul2(make_bf2(m[6], m[7]), ds2));
            }
        }
    }

    s_red[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
        float sum = s_red[0][lane];
        #pragma unroll
        for (int w = 1; w < NW; ++w) sum += s_red[w][lane];
        out[(int64_t)r * N + n] = __float2bfloat16_rn(sum);
    }
}

template <int NW>
__global__ void iq4nl_moe_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int act_div)
{
    __shared__ float s_x[NW][32];
    __shared__ float s_red[NW][32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int r = blockIdx.y;
    const int e = ids[r];
    const int tok = r / act_div;
    const int n = blockIdx.x * 32 + lane;
    const int K_b = K >> 5;
    const int64_t b_stride = (int64_t)18 * N;
    const uint8_t* exp_base = packed + (int64_t)e * K_b * b_stride;
    const __nv_bfloat16* x_base = x + (int64_t)tok * K;

    float acc = 0.0f;

    for (int kb = warp; kb < K_b; kb += NW) {
        s_x[warp][lane] = __bfloat162float(x_base[kb * 32 + lane]);
        __syncwarp();

        const uint8_t* b_ptr = exp_base + (int64_t)kb * b_stride;
        const __nv_bfloat16 d_bf = __float2bfloat16_rn(__half2float(reinterpret_cast<const half*>(b_ptr)[n]));
        const uint4 qs = reinterpret_cast<const uint4*>(b_ptr + (int64_t)2 * N)[n];
        const uint32_t qw[4] = {qs.x, qs.y, qs.z, qs.w};

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = qw[w];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte = (word >> (8 * b)) & 0xFFu;
                const int idx = w * 4 + b;
                const float wlo = __bfloat162float(__hmul(__float2bfloat16_rn(iq4nl_val_f(byte & 15u)), d_bf));
                const float whi = __bfloat162float(__hmul(__float2bfloat16_rn(iq4nl_val_f(byte >> 4)), d_bf));
                acc = fmaf(wlo, s_x[warp][idx], acc);
                acc = fmaf(whi, s_x[warp][idx + 16], acc);
            }
        }
    }

    s_red[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
        float sum = s_red[0][lane];
        #pragma unroll
        for (int w = 1; w < NW; ++w) sum += s_red[w][lane];
        out[(int64_t)r * N + n] = __float2bfloat16_rn(sum);
    }
}

// ============================================================================
// 3. Fused Bit-Exact Grouped Prefill for IQ1_S / IQ2_S / IQ3_XXS
//    TM = 16 tokens per CTA, TN = 128 output rows per CTA (4 warps).
//    Zero 680 MB workspace, zero gather/scatter, zero host sync!
// ============================================================================

constexpr int PF_TM = 16;

// Build sorted permutation perm[0..R-1] AND M-tiles (tile_exp, tile_start, tile_len) in 1 block
__global__ void build_prefill_tiles_kernel(
    const int32_t* __restrict__ ids,     // [R]
    int R, int E,
    int32_t* __restrict__ offs,          // [E] inclusive prefix sum (also usable by IQ4_NL)
    int32_t* __restrict__ perm,          // [R] sorted_pos -> routed_row
    int32_t* __restrict__ tile_exp,      // [max_tiles]
    int32_t* __restrict__ tile_start,    // [max_tiles]
    int32_t* __restrict__ tile_len,      // [max_tiles]
    int32_t* __restrict__ d_num_tiles)   // [1]
{
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_cur[128];

    int tid = threadIdx.x;
    if (tid < E) s_cnt[tid] = 0;
    __syncthreads();

    for (int r = tid; r < R; r += blockDim.x) {
        atomicAdd(&s_cnt[ids[r]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int ntiles = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            s_cur[e] = acc;
            int pos = acc;
            acc += c;
            offs[e] = acc;
            while (c > 0) {
                int len = c > PF_TM ? PF_TM : c;
                tile_exp[ntiles] = e;
                tile_start[ntiles] = pos;
                tile_len[ntiles] = len;
                ntiles++;
                pos += len;
                c -= len;
            }
        }
        d_num_tiles[0] = ntiles;
    }
    __syncthreads();

    for (int r = tid; r < R; r += blockDim.x) {
        int e = ids[r];
        int pos = atomicAdd(&s_cur[e], 1);
        perm[pos] = r;
    }
}

// Helper: load TM (up to 16) tokens x 256 bf16 into SMEM [TM][128] bf16x2 (128 threads)
__device__ __forceinline__ void block128_load_x_tile(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ tok_ids,
    int len, int sb, int K,
    __nv_bfloat162 (*s_x)[128],
    int tid)
{
    // 16 tokens * 32 uint4 = 512 uint4 -> 4 uint4 per thread!
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int idx = tid + iter * 128;
        int m = idx >> 5;      // 0..15
        int lane = idx & 31;   // 0..31
        if (m < len) {
            reinterpret_cast<uint4*>(s_x[m])[lane] =
                reinterpret_cast<const uint4*>(x + (int64_t)tok_ids[m] * K + sb * 256)[lane];
        } else {
            reinterpret_cast<uint4*>(s_x[m])[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__global__ void __launch_bounds__(128)
iq1s_moe_prefill_dot8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint16_t* __restrict__ lut_u16,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int act_div)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    __shared__ uint16_t s_lut[2048];               // 4 KB
    __shared__ __nv_bfloat162 s_x[PF_TM][128];     // 8 KB
    __shared__ int s_routed[PF_TM];
    __shared__ int s_tok[PF_TM];

    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) {
        reinterpret_cast<uint4*>(s_lut)[i] = reinterpret_cast<const uint4*>(lut_u16)[i];
    }
    const int e = tile_exp[tile_id];
    const int start = tile_start[tile_id];
    const int len = tile_len[tile_id];
    if (tid < len) {
        int r = perm[start + tid];
        s_routed[tid] = r;
        s_tok[tid] = r / act_div;
    }
    __syncthreads();

    const int n = blockIdx.x * 128 + tid;
    const bool valid_n = (n < N);
    const int K_sb = K >> 8;
    const int64_t sb_stride = (int64_t)50 * N;
    const uint8_t* exp_base = packed + (int64_t)e * K_sb * sb_stride;

    float acc[PF_TM];
    #pragma unroll
    for (int m = 0; m < PF_TM; ++m) acc[m] = 0.0f;

    for (int sb = 0; sb < K_sb; ++sb) {
        block128_load_x_tile(x, s_tok, len, sb, K, s_x, tid);
        __syncthreads();

        if (valid_n) {
            const uint8_t* sb_ptr = exp_base + (int64_t)sb * sb_stride;
            const __nv_bfloat16 d_bf = __float2bfloat16_rn(__half2float(reinterpret_cast<const half*>(sb_ptr)[n]));
            const uint4 qs0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)2 * N)[n];
            const uint4 qs1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)18 * N)[n];
            const uint4 qh4 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)34 * N)[n];

            const uint16_t* qh_arr = reinterpret_cast<const uint16_t*>(&qh4);
            const uint32_t qs_w[8] = {qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w};

            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t qhv = qh_arr[ib];
                const __nv_bfloat16 s_fac = __float2bfloat16_rn((float)(2 * ((qhv >> 12) & 7u) + 1));
                const __nv_bfloat16 sc = __hmul(__hmul(d_bf, s_fac), __float2bfloat16_rn(0.125f));
                const int delta = (qhv & 0x8000u) ? -9 : -7;
                const __nv_bfloat16 b0 = __hmul(__float2bfloat16_rn((float)(delta)), sc);
                const __nv_bfloat16 b1 = __hmul(__float2bfloat16_rn((float)(8 + delta)), sc);
                const __nv_bfloat16 b2 = __hmul(__float2bfloat16_rn((float)(16 + delta)), sc);
                const uint32_t qbytes = qs_w[ib];

                #pragma unroll
                for (int il = 0; il < 4; ++il) {
                    const uint32_t code = ((qbytes >> (8 * il)) & 0xFFu) | (((qhv >> (3 * il)) & 7u) << 8);
                    const uint32_t g16 = s_lut[code];
                    __nv_bfloat16 w[8];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        uint32_t sel = (g16 >> (2 * c)) & 3u;
                        w[c] = (sel == 0u) ? b0 : ((sel == 1u) ? b1 : b2);
                    }
                    const __nv_bfloat162 w01 = make_bf2(w[0], w[1]);
                    const __nv_bfloat162 w23 = make_bf2(w[2], w[3]);
                    const __nv_bfloat162 w45 = make_bf2(w[4], w[5]);
                    const __nv_bfloat162 w67 = make_bf2(w[6], w[7]);
                    const int xoff = ib * 16 + il * 4;

                    const int u4off = xoff >> 2;
                    #pragma unroll
                    for (int m = 0; m < PF_TM; ++m) {
                        uint4 xv = reinterpret_cast<const uint4*>(s_x[m])[u4off];
                        acc[m] += dot8_bf16_u4(xv, w01, w23, w45, w67);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_n) {
        #pragma unroll
        for (int m = 0; m < PF_TM; ++m) {
            if (m < len) out[(int64_t)s_routed[m] * N + n] = __float2bfloat16_rn(acc[m]);
        }
    }
}

__global__ void __launch_bounds__(128)
iq2s_moe_prefill_dot8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint64_t* __restrict__ lut_u64,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int act_div)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    __shared__ uint64_t s_lut[1024];               // 8 KB
    __shared__ __nv_bfloat162 s_x[PF_TM][128];     // 8 KB
    __shared__ int s_routed[PF_TM];
    __shared__ int s_tok[PF_TM];

    const int tid = threadIdx.x;
    for (int i = tid; i < 512; i += 128) {
        reinterpret_cast<uint4*>(s_lut)[i] = reinterpret_cast<const uint4*>(lut_u64)[i];
    }
    const int e = tile_exp[tile_id];
    const int start = tile_start[tile_id];
    const int len = tile_len[tile_id];
    if (tid < len) {
        int r = perm[start + tid];
        s_routed[tid] = r;
        s_tok[tid] = r / act_div;
    }
    __syncthreads();

    const int n = blockIdx.x * 128 + tid;
    const bool valid_n = (n < N);
    const int K_sb = K >> 8;
    const int64_t sb_stride = (int64_t)82 * N;
    const uint8_t* exp_base = packed + (int64_t)e * K_sb * sb_stride;

    float acc[PF_TM];
    #pragma unroll
    for (int m = 0; m < PF_TM; ++m) acc[m] = 0.0f;

    for (int sb = 0; sb < K_sb; ++sb) {
        block128_load_x_tile(x, s_tok, len, sb, K, s_x, tid);
        __syncthreads();

        if (valid_n) {
            const uint8_t* sb_ptr = exp_base + (int64_t)sb * sb_stride;
            const __nv_bfloat16 d_bf = __float2bfloat16_rn(__half2float(reinterpret_cast<const half*>(sb_ptr)[n]));
            const uint4 qs0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)2 * N)[n];
            const uint4 qs1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)18 * N)[n];
            const uint4 sg0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)34 * N)[n];
            const uint4 sg1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)50 * N)[n];
            const uint4 qhsc = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)66 * N)[n];

            const uint32_t qs_w[8] = {qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w};
            const uint32_t sg_w[8] = {sg0.x, sg0.y, sg0.z, sg0.w, sg1.x, sg1.y, sg1.z, sg1.w};
            const uint8_t* qh_b = reinterpret_cast<const uint8_t*>(&qhsc.x);
            const uint8_t* sc_b = reinterpret_cast<const uint8_t*>(&qhsc.z);

            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t qhv = qh_b[ib];
                const uint32_t scv = sc_b[ib];
                const uint32_t qw = qs_w[ib];
                const uint32_t sw = sg_w[ib];

                #pragma unroll
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const uint32_t nib = (half_idx == 0) ? (scv & 15u) : (scv >> 4);
                    const __nv_bfloat16 ds = __hmul(d_bf, __float2bfloat16_rn(((float)nib + 0.5f) * 0.25f));
                    const __nv_bfloat162 ds2 = __bfloat162bfloat162(ds);

                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int il = half_idx * 2 + h;
                        const uint32_t idx = ((qw >> (8 * il)) & 0xFFu) | ((qhv << (8 - 2 * il)) & 0x300u);
                        const uint32_t sign_byte = (sw >> (8 * il)) & 0xFFu;
                        const uint64_t grid8 = s_lut[idx];
                        const uint32_t glo = (uint32_t)(grid8 & 0xFFFFFFFFull);
                        const uint32_t ghi = (uint32_t)(grid8 >> 32);

                        __nv_bfloat16 mv[8];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            mv[c]     = bf16_neg_if(__float2bfloat16_rn((float)((glo >> (8 * c)) & 0xFFu)), (sign_byte & (1u << c)) != 0);
                            mv[c + 4] = bf16_neg_if(__float2bfloat16_rn((float)((ghi >> (8 * c)) & 0xFFu)), (sign_byte & (1u << (c + 4))) != 0);
                        }
                        const __nv_bfloat162 w01 = __hmul2(make_bf2(mv[0], mv[1]), ds2);
                        const __nv_bfloat162 w23 = __hmul2(make_bf2(mv[2], mv[3]), ds2);
                        const __nv_bfloat162 w45 = __hmul2(make_bf2(mv[4], mv[5]), ds2);
                        const __nv_bfloat162 w67 = __hmul2(make_bf2(mv[6], mv[7]), ds2);
                        const int xoff = ib * 16 + il * 4;

                        const int u4off = xoff >> 2;
                        #pragma unroll
                        for (int m = 0; m < PF_TM; ++m) {
                            uint4 xv = reinterpret_cast<const uint4*>(s_x[m])[u4off];
                            acc[m] += dot8_bf16_u4(xv, w01, w23, w45, w67);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_n) {
        #pragma unroll
        for (int m = 0; m < PF_TM; ++m) {
            if (m < len) out[(int64_t)s_routed[m] * N + n] = __float2bfloat16_rn(acc[m]);
        }
    }
}

__global__ void __launch_bounds__(128)
iq3xxs_moe_prefill_dot4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint32_t* __restrict__ lut_u32,
    const uint8_t* __restrict__ ksigns,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int act_div)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    __shared__ uint32_t s_lut[256];
    __shared__ uint8_t s_signs[128];
    __shared__ __nv_bfloat162 s_x[PF_TM][128];
    __shared__ int s_routed[PF_TM];
    __shared__ int s_tok[PF_TM];

    const int tid = threadIdx.x;
    for (int i = tid; i < 64; i += 128) {
        reinterpret_cast<uint4*>(s_lut)[i] = reinterpret_cast<const uint4*>(lut_u32)[i];
    }
    if (tid < 8) {
        reinterpret_cast<uint4*>(s_signs)[tid] = reinterpret_cast<const uint4*>(ksigns)[tid];
    }
    const int e = tile_exp[tile_id];
    const int start = tile_start[tile_id];
    const int len = tile_len[tile_id];
    if (tid < len) {
        int r = perm[start + tid];
        s_routed[tid] = r;
        s_tok[tid] = r / act_div;
    }
    __syncthreads();

    const int n = blockIdx.x * 128 + tid;
    const bool valid_n = (n < N);
    const int K_sb = K >> 8;
    const int64_t sb_stride = (int64_t)98 * N;
    const uint8_t* exp_base = packed + (int64_t)e * K_sb * sb_stride;

    float acc[PF_TM];
    #pragma unroll
    for (int m = 0; m < PF_TM; ++m) acc[m] = 0.0f;

    for (int sb = 0; sb < K_sb; ++sb) {
        block128_load_x_tile(x, s_tok, len, sb, K, s_x, tid);
        __syncthreads();

        if (valid_n) {
            const uint8_t* sb_ptr = exp_base + (int64_t)sb * sb_stride;
            const __nv_bfloat16 d_bf = __float2bfloat16_rn(__half2float(reinterpret_cast<const half*>(sb_ptr)[n]));
            const uint4 qs0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)2 * N)[n];
            const uint4 qs1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)18 * N)[n];
            const uint4 qs2 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)34 * N)[n];
            const uint4 qs3 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)50 * N)[n];
            const uint4 ct0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)66 * N)[n];
            const uint4 ct1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)82 * N)[n];

            const uint32_t qs_w[16] = {
                qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w,
                qs2.x, qs2.y, qs2.z, qs2.w, qs3.x, qs3.y, qs3.z, qs3.w
            };
            const uint32_t ct_w[8] = {ct0.x, ct0.y, ct0.z, ct0.w, ct1.x, ct1.y, ct1.z, ct1.w};

            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t ctrl = ct_w[ib];
                const __nv_bfloat16 ds = __hmul(d_bf, __float2bfloat16_rn(((float)(ctrl >> 28) + 0.5f) * 0.5f));
                const __nv_bfloat162 ds2 = __bfloat162bfloat162(ds);
                const uint32_t qlo = qs_w[ib * 2 + 0];
                const uint32_t qhi = qs_w[ib * 2 + 1];

                #pragma unroll
                for (int il = 0; il < 4; ++il) {
                    const uint32_t sign_byte = s_signs[(ctrl >> (7 * il)) & 127u];
                    const uint32_t qpair = (il < 2) ? (qlo >> (16 * il)) : (qhi >> (16 * (il - 2)));
                    const uint32_t g0 = s_lut[qpair & 0xFFu];
                    const uint32_t g1 = s_lut[(qpair >> 8) & 0xFFu];

                    __nv_bfloat16 mv[8];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        mv[c]     = bf16_neg_if(__float2bfloat16_rn((float)((g0 >> (8 * c)) & 0xFFu)), (sign_byte & (1u << c)) != 0);
                        mv[c + 4] = bf16_neg_if(__float2bfloat16_rn((float)((g1 >> (8 * c)) & 0xFFu)), (sign_byte & (1u << (c + 4))) != 0);
                    }
                    const __nv_bfloat162 w01 = __hmul2(make_bf2(mv[0], mv[1]), ds2);
                    const __nv_bfloat162 w23 = __hmul2(make_bf2(mv[2], mv[3]), ds2);
                    const __nv_bfloat162 w45 = __hmul2(make_bf2(mv[4], mv[5]), ds2);
                    const __nv_bfloat162 w67 = __hmul2(make_bf2(mv[6], mv[7]), ds2);
                    const int xoff = ib * 16 + il * 4;

                    const int u4off = xoff >> 2;
                    #pragma unroll
                    for (int m = 0; m < PF_TM; ++m) {
                        uint4 xv = reinterpret_cast<const uint4*>(s_x[m])[u4off];
                        acc[m] += dot4x2_bf16_u4(xv, w01, w23, w45, w67);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_n) {
        #pragma unroll
        for (int m = 0; m < PF_TM; ++m) {
            if (m < len) out[(int64_t)s_routed[m] * N + n] = __float2bfloat16_rn(acc[m]);
        }
    }
}

// ============================================================================
// 4. Dequant-to-BF16 Kernels (used by IQ4_NL prefill + ExpertStage.dense())
// ============================================================================

__global__ void dequant_iq1s_kn_bf16_kernel(
    const uint8_t* __restrict__ packed, const uint16_t* __restrict__ lut_u16,
    __nv_bfloat16* __restrict__ out_kn, int e_start, int N, int K_sb)
{
    __shared__ uint16_t s_lut[2048];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x)
        reinterpret_cast<uint4*>(s_lut)[i] = reinterpret_cast<const uint4*>(lut_u16)[i];
    __syncthreads();

    const int n = blockIdx.x * blockDim.x + tid;
    if (n >= N) return;
    const int sb = blockIdx.y, e_rel = blockIdx.z, e = e_start + e_rel, K = K_sb << 8;
    const uint8_t* sb_ptr = packed + ((int64_t)e * K_sb + sb) * ((int64_t)50 * N);
    const float d = __half2float(reinterpret_cast<const half*>(sb_ptr)[n]);
    const uint4 qs0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)2 * N)[n];
    const uint4 qs1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)18 * N)[n];
    const uint4 qh4 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)34 * N)[n];
    const uint16_t* qh_arr = reinterpret_cast<const uint16_t*>(&qh4);
    const uint32_t qs_w[8] = {qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w};
    __nv_bfloat16* dst = out_kn + ((int64_t)e_rel * K + (int64_t)sb * 256) * N + n;

    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t qhv = qh_arr[ib];
        const float dl = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
        const float delta = (qhv & 0x8000u) ? -0.125f : 0.125f;
        const __nv_bfloat16 b_m1 = __float2bfloat16_rn(dl * (-1.0f + delta));
        const __nv_bfloat16 b_0  = __float2bfloat16_rn(dl * ( 0.0f + delta));
        const __nv_bfloat16 b_p1 = __float2bfloat16_rn(dl * ( 1.0f + delta));
        const uint32_t qbytes = qs_w[ib];
        #pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t code = ((qbytes >> (8 * il)) & 0xFFu) | (((qhv >> (3 * il)) & 7u) << 8);
            const uint32_t g16 = s_lut[code];
            __nv_bfloat16* dp = dst + (int64_t)(ib * 32 + il * 8) * N;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint32_t sel = (g16 >> (2 * c)) & 3u;
                dp[(int64_t)c * N] = (sel == 0u) ? b_m1 : ((sel == 1u) ? b_0 : b_p1);
            }
        }
    }
}

__global__ void dequant_iq2s_kn_bf16_kernel(
    const uint8_t* __restrict__ packed, const uint64_t* __restrict__ lut_u64,
    __nv_bfloat16* __restrict__ out_kn, int e_start, int N, int K_sb)
{
    __shared__ uint64_t s_lut[1024];
    const int tid = threadIdx.x;
    for (int i = tid; i < 512; i += blockDim.x)
        reinterpret_cast<uint4*>(s_lut)[i] = reinterpret_cast<const uint4*>(lut_u64)[i];
    __syncthreads();

    const int n = blockIdx.x * blockDim.x + tid;
    if (n >= N) return;
    const int sb = blockIdx.y, e_rel = blockIdx.z, e = e_start + e_rel, K = K_sb << 8;
    const uint8_t* sb_ptr = packed + ((int64_t)e * K_sb + sb) * ((int64_t)82 * N);
    const float d = __half2float(reinterpret_cast<const half*>(sb_ptr)[n]);
    const uint4 qs0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)2 * N)[n];
    const uint4 qs1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)18 * N)[n];
    const uint4 sg0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)34 * N)[n];
    const uint4 sg1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)50 * N)[n];
    const uint4 qhsc = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)66 * N)[n];
    const uint32_t qs_w[8] = {qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w};
    const uint32_t sg_w[8] = {sg0.x, sg0.y, sg0.z, sg0.w, sg1.x, sg1.y, sg1.z, sg1.w};
    const uint8_t* qh_b = reinterpret_cast<const uint8_t*>(&qhsc.x);
    const uint8_t* sc_b = reinterpret_cast<const uint8_t*>(&qhsc.z);
    __nv_bfloat16* dst = out_kn + ((int64_t)e_rel * K + (int64_t)sb * 256) * N + n;

    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t qhv = qh_b[ib], scv = sc_b[ib], qw = qs_w[ib], sw = sg_w[ib];
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const float ds = d * (0.25f * (float)((half_idx == 0) ? (scv & 15u) : (scv >> 4)) + 0.125f);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int il = half_idx * 2 + h;
                const uint32_t idx = ((qw >> (8 * il)) & 0xFFu) | ((qhv << (8 - 2 * il)) & 0x300u);
                const uint32_t sign_byte = (sw >> (8 * il)) & 0xFFu;
                const uint64_t grid8 = s_lut[idx];
                const uint32_t glo = (uint32_t)(grid8 & 0xFFFFFFFFull), ghi = (uint32_t)(grid8 >> 32);
                __nv_bfloat16* dp = dst + (int64_t)(ib * 32 + il * 8) * N;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float m0 = ds * (float)((glo >> (8 * c)) & 0xFFu);
                    if (sign_byte & (1u << c)) m0 = -m0;
                    float m1 = ds * (float)((ghi >> (8 * c)) & 0xFFu);
                    if (sign_byte & (1u << (c + 4))) m1 = -m1;
                    dp[(int64_t)c * N] = __float2bfloat16_rn(m0);
                    dp[(int64_t)(c + 4) * N] = __float2bfloat16_rn(m1);
                }
            }
        }
    }
}

__global__ void dequant_iq3xxs_kn_bf16_kernel(
    const uint8_t* __restrict__ packed, const uint32_t* __restrict__ lut_u32, const uint8_t* __restrict__ ksigns,
    __nv_bfloat16* __restrict__ out_kn, int e_start, int N, int K_sb)
{
    __shared__ uint32_t s_lut[256];
    __shared__ uint8_t s_signs[128];
    const int tid = threadIdx.x;
    for (int i = tid; i < 64; i += blockDim.x)
        reinterpret_cast<uint4*>(s_lut)[i] = reinterpret_cast<const uint4*>(lut_u32)[i];
    if (tid < 8) reinterpret_cast<uint4*>(s_signs)[tid] = reinterpret_cast<const uint4*>(ksigns)[tid];
    __syncthreads();

    const int n = blockIdx.x * blockDim.x + tid;
    if (n >= N) return;
    const int sb = blockIdx.y, e_rel = blockIdx.z, e = e_start + e_rel, K = K_sb << 8;
    const uint8_t* sb_ptr = packed + ((int64_t)e * K_sb + sb) * ((int64_t)98 * N);
    const float d = __half2float(reinterpret_cast<const half*>(sb_ptr)[n]);
    const uint4 qs0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)2 * N)[n];
    const uint4 qs1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)18 * N)[n];
    const uint4 qs2 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)34 * N)[n];
    const uint4 qs3 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)50 * N)[n];
    const uint4 ct0 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)66 * N)[n];
    const uint4 ct1 = reinterpret_cast<const uint4*>(sb_ptr + (int64_t)82 * N)[n];
    const uint32_t qs_w[16] = {
        qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w,
        qs2.x, qs2.y, qs2.z, qs2.w, qs3.x, qs3.y, qs3.z, qs3.w
    };
    const uint32_t ct_w[8] = {ct0.x, ct0.y, ct0.z, ct0.w, ct1.x, ct1.y, ct1.z, ct1.w};
    __nv_bfloat16* dst = out_kn + ((int64_t)e_rel * K + (int64_t)sb * 256) * N + n;

    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t ctrl = ct_w[ib];
        const float ds = d * (0.5f * (float)(ctrl >> 28) + 0.25f);
        const uint32_t qlo = qs_w[ib * 2 + 0], qhi = qs_w[ib * 2 + 1];
        #pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t sign_byte = s_signs[(ctrl >> (7 * il)) & 127u];
            const uint32_t qpair = (il < 2) ? (qlo >> (16 * il)) : (qhi >> (16 * (il - 2)));
            const uint32_t g0 = s_lut[qpair & 0xFFu], g1 = s_lut[(qpair >> 8) & 0xFFu];
            __nv_bfloat16* dp = dst + (int64_t)(ib * 32 + il * 8) * N;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float m0 = ds * (float)((g0 >> (8 * c)) & 0xFFu);
                if (sign_byte & (1u << c)) m0 = -m0;
                float m1 = ds * (float)((g1 >> (8 * c)) & 0xFFu);
                if (sign_byte & (1u << (c + 4))) m1 = -m1;
                dp[(int64_t)c * N] = __float2bfloat16_rn(m0);
                dp[(int64_t)(c + 4) * N] = __float2bfloat16_rn(m1);
            }
        }
    }
}

__global__ void dequant_iq4nl_kn_bf16_kernel(
    const uint8_t* __restrict__ packed, __nv_bfloat16* __restrict__ out_kn,
    int e_start, int N, int K_b)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const int kb = blockIdx.y, e_rel = blockIdx.z, e = e_start + e_rel, K = K_b << 5;
    const uint8_t* b_ptr = packed + ((int64_t)e * K_b + kb) * ((int64_t)18 * N);
    const __nv_bfloat16 d_bf = __float2bfloat16_rn(__half2float(reinterpret_cast<const half*>(b_ptr)[n]));
    const uint4 qs = reinterpret_cast<const uint4*>(b_ptr + (int64_t)2 * N)[n];
    const uint32_t qw[4] = {qs.x, qs.y, qs.z, qs.w};
    __nv_bfloat16* dst = out_kn + ((int64_t)e_rel * K + (int64_t)kb * 32) * N + n;

    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = qw[w];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte = (word >> (8 * b)) & 0xFFu;
            const int idx = w * 4 + b;
            dst[(int64_t)idx * N] = __hmul(__float2bfloat16_rn(iq4nl_val_f(byte & 15u)), d_bf);
            dst[(int64_t)(idx + 16) * N] = __hmul(__float2bfloat16_rn(iq4nl_val_f(byte >> 4)), d_bf);
        }
    }
}

__global__ void gather_bf16_rows_kernel(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ perm,
    __nv_bfloat16* __restrict__ x_sorted, int R, int K, int act_div)
{
    int pos = blockIdx.x;
    if (pos >= R) return;
    int src_row = perm[pos] / act_div;
    const uint4* src = reinterpret_cast<const uint4*>(x + (int64_t)src_row * K);
    uint4* dst = reinterpret_cast<uint4*>(x_sorted + (int64_t)pos * K);
    int n_u4 = K >> 3;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = src[i];
}

__global__ void scatter_bf16_rows_kernel(
    const __nv_bfloat16* __restrict__ y_sorted, const int32_t* __restrict__ perm,
    __nv_bfloat16* __restrict__ y_out, int pos_offset, int count, int N)
{
    int idx = blockIdx.x;
    if (idx >= count) return;
    int dst_row = perm[pos_offset + idx];
    const uint4* src = reinterpret_cast<const uint4*>(y_sorted + (int64_t)idx * N);
    uint4* dst = reinterpret_cast<uint4*>(y_out + (int64_t)dst_row * N);
    int n_u4 = N >> 3;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = src[i];
}

} // namespace

extern "C" {

int iq_repack(const void* raw, void* packed, int ggml_type, int E, int N, int K, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 128;
    int bx = (N + threads - 1) / threads;
    if (ggml_type == 19) {
        repack_iq_kernel<50, 3><<<dim3(bx, K >> 8, E), threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(raw), reinterpret_cast<uint8_t*>(packed), E, N, K >> 8);
    } else if (ggml_type == 22) {
        repack_iq_kernel<82, 5><<<dim3(bx, K >> 8, E), threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(raw), reinterpret_cast<uint8_t*>(packed), E, N, K >> 8);
    } else if (ggml_type == 18) {
        repack_iq_kernel<98, 6><<<dim3(bx, K >> 8, E), threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(raw), reinterpret_cast<uint8_t*>(packed), E, N, K >> 8);
    } else if (ggml_type == 20) {
        repack_iq_kernel<18, 1><<<dim3(bx, K >> 5, E), threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(raw), reinterpret_cast<uint8_t*>(packed), E, N, K >> 5);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

int iq_moe_gemv(
    const void* x, const void* packed,
    const void* lut1, const void* lut2,
    const void* ids, void* out,
    int ggml_type, int R, int N, int K, int act_div,
    void* stream_ptr)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(N >> 5, R);
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x);
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(packed);
    const int32_t* idp = reinterpret_cast<const int32_t*>(ids);
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out);

    if (ggml_type == 19) {
        iq1s_moe_gemv_kernel<3><<<grid, 96, 0, stream>>>(
            xp, wp, reinterpret_cast<const uint16_t*>(lut1), idp, op, N, K, act_div);
    } else if (ggml_type == 22) {
        iq2s_moe_gemv_kernel<3><<<grid, 96, 0, stream>>>(
            xp, wp, reinterpret_cast<const uint64_t*>(lut1), idp, op, N, K, act_div);
    } else if (ggml_type == 18) {
        iq3xxs_moe_gemv_kernel<3><<<grid, 96, 0, stream>>>(
            xp, wp, reinterpret_cast<const uint32_t*>(lut1), reinterpret_cast<const uint8_t*>(lut2), idp, op, N, K, act_div);
    } else if (ggml_type == 20) {
        iq4nl_moe_gemv_kernel<4><<<grid, 128, 0, stream>>>(
            xp, wp, idp, op, N, K, act_div);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

int iq_moe_prefill_fused(
    const void* x, const void* packed,
    const void* lut1, const void* lut2,
    const void* ids, void* offs, void* perm,
    void* tile_exp, void* tile_start, void* tile_len, void* d_num_tiles,
    void* out, int ggml_type, int R, int E, int N, int K, int act_div,
    void* stream_ptr)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    build_prefill_tiles_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(ids), R, E,
        reinterpret_cast<int32_t*>(offs), reinterpret_cast<int32_t*>(perm),
        reinterpret_cast<int32_t*>(tile_exp), reinterpret_cast<int32_t*>(tile_start),
        reinterpret_cast<int32_t*>(tile_len), reinterpret_cast<int32_t*>(d_num_tiles));
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    const int max_tiles = (R + PF_TM - 1) / PF_TM + E;
    dim3 grid((N + 127) / 128, max_tiles);
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x);
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(packed);
    const int32_t* pp = reinterpret_cast<const int32_t*>(perm);
    const int32_t* te = reinterpret_cast<const int32_t*>(tile_exp);
    const int32_t* ts = reinterpret_cast<const int32_t*>(tile_start);
    const int32_t* tl = reinterpret_cast<const int32_t*>(tile_len);
    const int32_t* dnt = reinterpret_cast<const int32_t*>(d_num_tiles);
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out);

    if (ggml_type == 19) {
        iq1s_moe_prefill_dot8_kernel<<<grid, 128, 0, stream>>>(
            xp, wp, reinterpret_cast<const uint16_t*>(lut1), pp, te, ts, tl, dnt, op, N, K, act_div);
    } else if (ggml_type == 22) {
        iq2s_moe_prefill_dot8_kernel<<<grid, 128, 0, stream>>>(
            xp, wp, reinterpret_cast<const uint64_t*>(lut1), pp, te, ts, tl, dnt, op, N, K, act_div);
    } else if (ggml_type == 18) {
        iq3xxs_moe_prefill_dot4_kernel<<<grid, 128, 0, stream>>>(
            xp, wp, reinterpret_cast<const uint32_t*>(lut1), reinterpret_cast<const uint8_t*>(lut2),
            pp, te, ts, tl, dnt, op, N, K, act_div);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

int iq_dequant_kn_bf16(
    const void* packed, const void* lut1, const void* lut2,
    void* out_kn, int ggml_type, int e_start, int e_count, int N, int K,
    void* stream_ptr)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 128;
    int bx = (N + threads - 1) / threads;
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(packed);
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out_kn);

    if (ggml_type == 19) {
        dequant_iq1s_kn_bf16_kernel<<<dim3(bx, K >> 8, e_count), threads, 0, stream>>>(
            wp, reinterpret_cast<const uint16_t*>(lut1), op, e_start, N, K >> 8);
    } else if (ggml_type == 22) {
        dequant_iq2s_kn_bf16_kernel<<<dim3(bx, K >> 8, e_count), threads, 0, stream>>>(
            wp, reinterpret_cast<const uint64_t*>(lut1), op, e_start, N, K >> 8);
    } else if (ggml_type == 18) {
        dequant_iq3xxs_kn_bf16_kernel<<<dim3(bx, K >> 8, e_count), threads, 0, stream>>>(
            wp, reinterpret_cast<const uint32_t*>(lut1), reinterpret_cast<const uint8_t*>(lut2), op, e_start, N, K >> 8);
    } else if (ggml_type == 20) {
        dequant_iq4nl_kn_bf16_kernel<<<dim3(bx, K >> 5, e_count), threads, 0, stream>>>(
            wp, op, e_start, N, K >> 5);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

int iq_prefill_sort_gather(
    const void* x, const void* ids, int R, int E, int K, int act_div,
    void* offs, void* perm, void* tile_exp, void* tile_start, void* tile_len, void* d_num_tiles,
    void* x_sorted, void* stream_ptr)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    build_prefill_tiles_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(ids), R, E,
        reinterpret_cast<int32_t*>(offs), reinterpret_cast<int32_t*>(perm),
        reinterpret_cast<int32_t*>(tile_exp), reinterpret_cast<int32_t*>(tile_start),
        reinterpret_cast<int32_t*>(tile_len), reinterpret_cast<int32_t*>(d_num_tiles));
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    gather_bf16_rows_kernel<<<R, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const int32_t*>(perm),
        reinterpret_cast<__nv_bfloat16*>(x_sorted), R, K, act_div);
    return (int)cudaGetLastError();
}

int iq_prefill_scatter(
    const void* y_sorted, const void* perm, void* y_out,
    int pos_offset, int count, int N, void* stream_ptr)
{
    if (count <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    scatter_bf16_rows_kernel<<<count, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(y_sorted),
        reinterpret_cast<const int32_t*>(perm),
        reinterpret_cast<__nv_bfloat16*>(y_out), pos_offset, count, N);
    return (int)cudaGetLastError();
}

} // extern "C"

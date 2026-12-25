// SPDX-License-Identifier: Apache-2.0
// CUDA kernels for Muse-Glimmer-1.5-30B multi-format dense serving:
//   1. Meta official QAT INT4 (`fractional_q4`, uint4 nibbles + fp16 scale/offset, gs=256)
//   2. FITQ 1.0 (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6` 16x16 trellis tiles + RHT)
//   3. Basalt Dense STQ (`PAIR1` pair1-w16-v1, pair-major [OT/2][IT][2][n] u16 + H_128)
//   4. Honey E8xE8 Lattice (`q_int8`, `g_uint8`, `row_s`, `CENTROIDS` + RHT-512)
//   5. Generic power-of-2 block Walsh-Hadamard transform (B in {128..4096}) with bitfield signs or fp16 scale.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// 1. Meta Official QAT INT4 (`fractional_q4`, group_size=256) -> BF16
// ============================================================================
__global__ void meta_int4_dequant_bf16_kernel(
    const uint8_t* __restrict__ packed,
    const __half* __restrict__ scale,
    const __half* __restrict__ offset,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K,
    int group_size
) {
    const int64_t half_k = K >> 1;
    const int64_t total_bytes = (int64_t)N * half_k;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_bytes) return;

    const int row = (int)(idx / half_k);
    const int col_pair = (int)(idx - (int64_t)row * half_k);
    const int col = col_pair << 1;
    const int grp = col / group_size;
    const int64_t g_idx = (int64_t)row * (K / group_size) + grp;

    const float sc = __half2float(scale[g_idx]);
    const float off = __half2float(offset[g_idx]);
    const uint8_t byte = packed[idx];
    const float q0 = (float)(byte & 0x0Fu);
    const float q1 = (float)(byte >> 4);

    const int64_t out_idx = (int64_t)row * K + col;
    out[out_idx]     = __float2bfloat16_rn((q0 + off) * sc);
    out[out_idx + 1] = __float2bfloat16_rn((q1 + off) * sc);
}

// ============================================================================
// 2. FITQ 1.0 (`FitqPacked` 16x16 trellis tiles) -> BF16
// ============================================================================
struct FitqGeom {
    uint32_t L, words, coarse_bits, fine_bits, nibbles, sc, delta;
    float centre;
};

__device__ __forceinline__ FitqGeom fitq_geom(int code_id) {
    // 0:t2, 1:t2p5, 2:t3, 3:t3p5, 4:t4, 5:t5, 6:t6
    switch (code_id) {
        case 0: return {32, 16,  8, 0, 0, 1, 0, 126.35546875f};
        case 1: return {32, 20, 10, 0, 0, 1, 0, 126.35546875f};
        case 2: return {32, 24, 12, 0, 0, 1, 0, 126.35546875f};
        case 3: return {24, 28,  6, 2, 2, 1, 4, 21.0f};
        case 4: return {32, 32,  8, 2, 3, 1, 4, 28.5f};
        case 5: return {32, 40,  8, 3, 3, 4, 7, 114.5f};
        case 6: return {32, 48,  8, 4, 3, 4, 3, 112.5f};
        default: return {32, 24, 12, 0, 0, 1, 0, 126.35546875f};
    }
}

__device__ __forceinline__ uint32_t fitq_k_t2(uint32_t phase) {
    return phase == 0 ? 0x229C08B7u : phase == 1 ? 0x1721C301u :
           phase == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
}
__device__ __forceinline__ uint32_t fitq_k0(uint32_t phase) {
    return phase == 0 ? 0xA4B0A0D3u : phase == 1 ? 0x56A38BFBu :
           phase == 2 ? 0x67BC822Du : 0xED744423u;
}
__device__ __forceinline__ uint32_t fitq_k1(uint32_t phase) {
    return phase == 0 ? 0xCA260199u : phase == 1 ? 0xE0A3BAE7u :
           phase == 2 ? 0x30541CA5u : 0x6764AA37u;
}

__device__ __forceinline__ uint32_t fitq_slice(const uint32_t* p, uint32_t start, uint32_t len) {
    const uint32_t widx = start >> 5;
    const uint32_t s = start & 31u;
    uint32_t x = p[widx] << s;
    if (s + len > 32u) x |= p[widx + 1] >> (32u - s);
    return x >> (32u - len);
}

__device__ __forceinline__ uint32_t fitq_window(const uint32_t* p, uint32_t bits, uint32_t end, uint32_t len) {
    if (end >= len) return fitq_slice(p, end - len, len);
    const uint32_t wrap = len - end;
    return (fitq_slice(p, bits - wrap, wrap) << end) | fitq_slice(p, 0, end);
}

__device__ __forceinline__ uint32_t fitq_fine(const uint32_t* p, uint32_t t, uint32_t width) {
    if (width == 2u) return (p[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    if (width == 4u) return (p[t >> 1] >> (4u * (t & 1u))) & 0x0f0f0f0fu;
    const uint32_t* g = p + 3u * (t >> 3);
    const uint32_t i = t & 7u;
    if (i < 6u) return (g[i >> 1] >> (3u * (i & 1u))) & 0x07070707u;
    if (i == 6u) return ((g[0] >> 6) & 0x03030303u) | ((g[1] >> 4) & 0x04040404u);
    return ((g[1] >> 7) & 0x01010101u) | ((g[2] >> 5) & 0x06060606u);
}

__device__ __forceinline__ uint32_t fitq_decode_four(const FitqGeom& g, const uint32_t* tile, uint32_t t) {
    const uint32_t bits = 64u * g.coarse_bits;
    const uint32_t phase = t & 3u;
    const uint32_t state = fitq_window(tile, bits, (t + 1u) * g.coarse_bits, g.L);
    if (!g.fine_bits) {
        const uint32_t r = state * fitq_k_t2(phase);
        return r + (r & 0x87878787u) * 0x11u;
    }
    constexpr uint32_t mask = 0x0f0f0f0fu;
    const uint32_t a = state * fitq_k0(phase);
    uint32_t coarse = (a & mask) + ((a >> 4) & mask);
    if (g.nibbles == 3u) coarse += (state * fitq_k1(phase)) & mask;
    const uint32_t* planes = tile + ((bits + 31u) >> 5);
    return coarse * g.sc + fitq_fine(planes, t, g.fine_bits) * g.delta;
}

__global__ void fitq10_dequant_bf16_kernel(
    const uint32_t* __restrict__ streams,
    const __half* __restrict__ s_row,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K,
    int code_id,
    float unit_val
) {
    // One thread per 4-column group (step t in 0..63) inside one 16x16 tile.
    const FitqGeom g = fitq_geom(code_id);
    const int tc_cnt = K >> 4;
    const int tr_cnt = N >> 4;
    const int64_t total_steps = (int64_t)tr_cnt * tc_cnt * 64;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_steps) return;

    const int64_t tile_idx = idx >> 6;
    const uint32_t step = (uint32_t)(idx & 63);
    const int tr = (int)(tile_idx / tc_cnt);
    const int tc = (int)(tile_idx - (int64_t)tr * tc_cnt);

    const uint32_t* tile = streams + tile_idx * g.words;
    const uint32_t q4 = fitq_decode_four(g, tile, step);

    const int r = (tr << 4) + (int)(step >> 2);
    const int c0 = (tc << 4) + (int)((step & 3u) << 2);
    const float sc = unit_val * __half2float(s_row[r]);
    const int64_t base = (int64_t)r * K + c0;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float qv = (float)((q4 >> (8 * i)) & 0xFFu);
        out[base + i] = __float2bfloat16_rn((qv - g.centre) * sc);
    }
}

// ============================================================================
// 3. Basalt Dense STQ (`PAIR1` pair1-w16-v1, pair-major) -> BF16
// ============================================================================
struct StqPairConst {
    uint32_t mult;
    int rot;
    uint32_t mask0;
    uint32_t mask1;
};

__device__ __constant__ StqPairConst kStqPairRows[25] = {
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n16
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n18
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n20
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n22
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n24
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n26
    {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n28
    {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n30
    {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n32
    {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},  // n34
    {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},  // n36
    {0x46C63E17u, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n38
    {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},  // n40
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n42
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n44
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n46
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n48
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n50
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n52
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n54
    {0x82439F67u, 19, 0x8E6E8F9Au, 0x8E258FAEu},  // n56
    {0xE2C7FC0Du, 19, 0x8F408FB0u, 0x8F918F89u},  // n58
    {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},  // n60
    {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},  // n62
    {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},  // n64
};

__device__ __forceinline__ uint32_t stq_rotl32(uint32_t v, int r) {
    return (v << r) | (v >> (32 - r));
}

__device__ __forceinline__ float stq_half_sum_scaled(uint32_t h) {
    const float lo = __half2float(__ushort_as_half((uint16_t)(h & 0xffffu)));
    const float hi = __half2float(__ushort_as_half((uint16_t)(h >> 16)));
    const __half sum = __float2half_rn(lo + hi);
    return __half2float(__float2half_rn(__half2float(sum) * 4096.0f));
}

__global__ void basalt_stq_dequant_bf16_kernel(
    const uint32_t* __restrict__ trellis_u32,
    __nv_bfloat16* __restrict__ out,  // [rows, K]
    int rows,
    int K,
    int rate_n
) {
    // 1 thread per pair j in 0..127 inside each 16x16 tile (nt in 0..rows/16-1, kt in 0..K/16-1).
    const int it = K >> 4;
    const int ot = rows >> 4;
    const int nw = rate_n >> 1;  // u32 words per 16x16 tile
    const int64_t total_pairs = (int64_t)ot * it * 128;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    const int64_t tile_idx = idx >> 7;
    const int j = (int)(idx & 127);
    const int nt = (int)(tile_idx / it);
    const int kt = (int)(tile_idx - (int64_t)nt * it);

    // Pair-major tile layout: [OT/2][IT][2][nw] u32
    const int64_t tile_u32_off = ((int64_t)(nt >> 1) * it + kt) * (2 * nw) + (int64_t)(nt & 1) * nw;
    const uint32_t* tile = trellis_u32 + tile_u32_off;

    const int e = ((2 * j + 2) * rate_n) >> 4;
    const int hi = (e - 1) >> 5;
    const int lo = (hi + nw - 1) % nw;
    const uint64_t v = ((uint64_t)tile[lo] << 32) | (uint64_t)tile[hi];
    const uint32_t cw = (uint32_t)(v >> (((hi + 1) << 5) - e)) & 0xFFFFu;

    const StqPairConst p = kStqPairRows[(rate_n - 16) >> 1];
    const uint32_t prod = cw * p.mult;
    const float w0 = stq_half_sum_scaled(prod & p.mask0);
    const float w1 = stq_half_sum_scaled(stq_rotl32(prod, p.rot) & p.mask1);

    const int in_off = 2 * ((j >> 2) & 3) + 8 * (j & 1);
    const int out_off = (j >> 4) + 8 * ((j >> 1) & 1);

    const int r = (nt << 4) + out_off;
    const int c = (kt << 4) + in_off;
    const int64_t base = (int64_t)r * K + c;
    out[base]     = __float2bfloat16_rn(w0);
    out[base + 1] = __float2bfloat16_rn(w1);
}

// ============================================================================
// 4. Honey E8xE8 (`q_int8`, `g_uint8`, `row_s`, `centroids`) -> BF16
// ============================================================================
__global__ void honey_e8_dequant_bf16_kernel(
    const int8_t* __restrict__ q,
    const uint8_t* __restrict__ g,
    const __half* __restrict__ row_s,
    const float* __restrict__ centroids,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int cols
) {
    // 1 thread per 16D E8xE8 vector
    const int blocks_per_row = cols >> 4;
    const int64_t total_blocks = (int64_t)rows * blocks_per_row;
    const int64_t bidx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blocks) return;

    const int r = (int)(bidx / blocks_per_row);
    const int64_t base = bidx << 4;
    int norm2 = 0;
    int8_t vals[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int8_t v = q[base + i];
        vals[i] = v;
        norm2 += (int)v * (int)v;
    }
    const float factor = (4.0f * centroids[g[bidx]] * __half2float(row_s[r])) * rsqrtf((float)norm2);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        out[base + i] = __float2bfloat16_rn((float)vals[i] * factor);
    }
}

// ============================================================================
// 5. Power-of-2 Block Walsh-Hadamard Transform (B in {128..4096}) in BF16
//    Supports pre-Hadamard or post-Hadamard sign bitfield OR fp16 vector scale.
// ============================================================================
template <int BLOCK, int THREADS>
__global__ void fwht_sign_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    const uint8_t* __restrict__ sign_bits,  // optional bitfield (bit=1 -> -1.0f)
    const __half* __restrict__ vec_f16,     // optional fp16 scale vector (suh/svh or +-1)
    int rows,
    int dim,
    int apply_before,                       // 1: scale/sign before FWHT (input); 0: after FWHT (output)
    float inv_sqrt_b
) {
    __shared__ float sm[BLOCK];
    constexpr int ELEMS = BLOCK / THREADS;
    const int nblocks = dim / BLOCK;
    const int row = blockIdx.x / nblocks;
    const int blk = blockIdx.x - row * nblocks;
    if (row >= rows) return;

    const int col_base = blk * BLOCK;
    const int64_t row_off = (int64_t)row * dim + col_base;
    const int tid = threadIdx.x;

    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        const int loc = tid + e * THREADS;
        const int col = col_base + loc;
        float v = __bfloat162float(x[row_off + loc]);
        if (apply_before) {
            if (sign_bits != nullptr) {
                if ((sign_bits[col >> 3] >> (col & 7)) & 1u) v = -v;
            }
            if (vec_f16 != nullptr) {
                v *= __half2float(vec_f16[col]);
            }
        }
        sm[loc] = v;
    }
    __syncthreads();

    for (int step = 1; step < BLOCK; step <<= 1) {
        const int stride = step << 1;
        for (int idx = tid; idx < (BLOCK >> 1); idx += THREADS) {
            const int g = idx / step;
            const int k = idx - g * step;
            const int i0 = g * stride + k;
            const int i1 = i0 + step;
            const float a = sm[i0];
            const float b = sm[i1];
            sm[i0] = a + b;
            sm[i1] = a - b;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        const int loc = tid + e * THREADS;
        const int col = col_base + loc;
        float v = sm[loc] * inv_sqrt_b;
        if (!apply_before) {
            if (sign_bits != nullptr) {
                if ((sign_bits[col >> 3] >> (col & 7)) & 1u) v = -v;
            }
            if (vec_f16 != nullptr) {
                v *= __half2float(vec_f16[col]);
            }
        }
        y[row_off + loc] = __float2bfloat16_rn(v);
    }
}

}  // namespace

extern "C" {

int meta_int4_dequant_bf16_c(
    const void* packed, const void* scale, const void* offset, void* out,
    int N, int K, int group_size, void* stream
) {
    const int64_t total_bytes = (int64_t)N * (K >> 1);
    const int threads = 256;
    const int blocks = (int)((total_bytes + threads - 1) / threads);
    meta_int4_dequant_bf16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)packed, (const __half*)scale, (const __half*)offset,
        (__nv_bfloat16*)out, N, K, group_size
    );
    return (int)cudaGetLastError();
}

int fitq10_dequant_bf16_c(
    const void* streams, const void* s_row, void* out,
    int N, int K, int code_id, float unit_val, void* stream
) {
    const int64_t total_steps = (int64_t)(N >> 4) * (K >> 4) * 64;
    const int threads = 256;
    const int blocks = (int)((total_steps + threads - 1) / threads);
    fitq10_dequant_bf16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const uint32_t*)streams, (const __half*)s_row, (__nv_bfloat16*)out,
        N, K, code_id, unit_val
    );
    return (int)cudaGetLastError();
}

int basalt_stq_dequant_bf16_c(
    const void* trellis_u32, void* out,
    int rows, int K, int rate_n, void* stream
) {
    const int64_t total_pairs = (int64_t)(rows >> 4) * (K >> 4) * 128;
    const int threads = 256;
    const int blocks = (int)((total_pairs + threads - 1) / threads);
    basalt_stq_dequant_bf16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const uint32_t*)trellis_u32, (__nv_bfloat16*)out, rows, K, rate_n
    );
    return (int)cudaGetLastError();
}

int honey_e8_dequant_bf16_c(
    const void* q, const void* g, const void* row_s, const void* centroids,
    void* out, int rows, int cols, void* stream
) {
    const int64_t total_blocks = (int64_t)rows * (cols >> 4);
    const int threads = 256;
    const int blocks = (int)((total_blocks + threads - 1) / threads);
    honey_e8_dequant_bf16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const int8_t*)q, (const uint8_t*)g, (const __half*)row_s, (const float*)centroids,
        (__nv_bfloat16*)out, rows, cols
    );
    return (int)cudaGetLastError();
}

int fwht_sign_bf16_c(
    const void* x, void* y, const void* sign_bits, const void* vec_f16,
    int rows, int dim, int block_size, int apply_before, void* stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    const int grid = rows * (dim / block_size);
    const float inv_s = 1.0f / sqrtf((float)block_size);
    cudaStream_t st = (cudaStream_t)stream;
    switch (block_size) {
        case 128:
            fwht_sign_bf16_kernel<128, 64><<<grid, 64, 0, st>>>(
                (const __nv_bfloat16*)x, (__nv_bfloat16*)y, (const uint8_t*)sign_bits,
                (const __half*)vec_f16, rows, dim, apply_before, inv_s);
            break;
        case 256:
            fwht_sign_bf16_kernel<256, 128><<<grid, 128, 0, st>>>(
                (const __nv_bfloat16*)x, (__nv_bfloat16*)y, (const uint8_t*)sign_bits,
                (const __half*)vec_f16, rows, dim, apply_before, inv_s);
            break;
        case 512:
            fwht_sign_bf16_kernel<512, 256><<<grid, 256, 0, st>>>(
                (const __nv_bfloat16*)x, (__nv_bfloat16*)y, (const uint8_t*)sign_bits,
                (const __half*)vec_f16, rows, dim, apply_before, inv_s);
            break;
        case 1024:
            fwht_sign_bf16_kernel<1024, 512><<<grid, 512, 0, st>>>(
                (const __nv_bfloat16*)x, (__nv_bfloat16*)y, (const uint8_t*)sign_bits,
                (const __half*)vec_f16, rows, dim, apply_before, inv_s);
            break;
        case 2048:
            fwht_sign_bf16_kernel<2048, 512><<<grid, 512, 0, st>>>(
                (const __nv_bfloat16*)x, (__nv_bfloat16*)y, (const uint8_t*)sign_bits,
                (const __half*)vec_f16, rows, dim, apply_before, inv_s);
            break;
        case 4096:
            fwht_sign_bf16_kernel<4096, 1024><<<grid, 1024, 0, st>>>(
                (const __nv_bfloat16*)x, (__nv_bfloat16*)y, (const uint8_t*)sign_bits,
                (const __half*)vec_f16, rows, dim, apply_before, inv_s);
            break;
        default:
            return -1;
    }
    return (int)cudaGetLastError();
}

}  // extern "C"

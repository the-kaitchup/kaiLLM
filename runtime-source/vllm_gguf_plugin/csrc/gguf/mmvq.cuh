// copied and adapted from https://github.com/ggerganov/llama.cpp/blob/b2899/ggml-cuda/mmvq.cu

// NV input vectors per wave.  NV = 1: one block of the grid's second dimension per vector, as in llama.cpp b2899.
// AMD GPUs use NV up to 4 (mul_mat_vec_q_launch): a wave then computes one output row for NV vectors, so a few rows
// of activations (several sequences decoding, draft tokens being verified) read and unpack the weights once instead
// of once per vector.  For every vector the partial sums and their order are those of NV = 1.
#if defined(USE_ROCM)
// Unpack-once multi-vector dot helpers for the five hot GGUF formats on ROCm:
// decode each weight block's quants and scales ONCE per K-step and reuse them across NV = 1..4 activation rows,
// preserving the exact per-vector arithmetic and accumulation order of vec_dot_*_q8_1 (0-ULP "rows as alone").
// Each block's value is its own statement, as the vec_dot_*_q8_1 call's return value is: with contraction decided
// per expression (gguf_kernel.cu), adding it to the running sum is not fused with its last multiply.
template <typename block_q_t, int NV>
struct VecDotMulti {
    static __device__ __forceinline__ void accum(
        const block_q_t * __restrict__ bx, const block_q8_1 * __restrict__ y,
        int y_stride, int iby_off, int iqs, int vec, vec_dot_q_cuda_t fn, float (&tmp)[NV]) {
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            tmp[v] += fn(bx, &y[(vec + v) * y_stride + iby_off], iqs);
        }
    }
};

template <int NV>
struct VecDotMulti<block_q8_0, NV> {
    static __device__ __forceinline__ void accum(
        const block_q8_0 * __restrict__ bx, const block_q8_1 * __restrict__ y,
        int y_stride, int iby_off, int iqs, int vec, vec_dot_q_cuda_t, float (&tmp)[NV]) {
        const int v0 = get_int_from_int8(bx->qs, iqs + 0);
        const int v1 = get_int_from_int8(bx->qs, iqs + 1);
        const float d8_0 = __half2float(bx->d);
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const block_q8_1 * bq8 = &y[(vec + v) * y_stride + iby_off];
            const int u0 = get_int_from_int8_aligned(bq8->qs, iqs + 0);
            const int u1 = get_int_from_int8_aligned(bq8->qs, iqs + 1);
            int sumi = 0;
            sumi = __dp4a(v0, u0, sumi);
            sumi = __dp4a(v1, u1, sumi);
            const float r = d8_0 * __low2float(bq8->ds) * sumi;
            tmp[v] += r;
        }
    }
};

template <int NV>
struct VecDotMulti<block_q4_0, NV> {
    static __device__ __forceinline__ void accum(
        const block_q4_0 * __restrict__ bx, const block_q8_1 * __restrict__ y,
        int y_stride, int iby_off, int iqs, int vec, vec_dot_q_cuda_t, float (&tmp)[NV]) {
        const int r0 = get_int_from_uint8(bx->qs, iqs + 0);
        const int r1 = get_int_from_uint8(bx->qs, iqs + 1);
        const int vi00 = (r0 >> 0) & 0x0F0F0F0F;
        const int vi01 = (r0 >> 4) & 0x0F0F0F0F;
        const int vi10 = (r1 >> 0) & 0x0F0F0F0F;
        const int vi11 = (r1 >> 4) & 0x0F0F0F0F;
        const float d4 = __half2float(bx->d);
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const block_q8_1 * bq8 = &y[(vec + v) * y_stride + iby_off];
            int sumi = 0;
            sumi = __dp4a(vi00, get_int_from_int8_aligned(bq8->qs, iqs + 0), sumi);
            sumi = __dp4a(vi01, get_int_from_int8_aligned(bq8->qs, iqs + 0 + QI4_0), sumi);
            sumi = __dp4a(vi10, get_int_from_int8_aligned(bq8->qs, iqs + 1), sumi);
            sumi = __dp4a(vi11, get_int_from_int8_aligned(bq8->qs, iqs + 1 + QI4_0), sumi);
            const float2 ds8f = __half22float2(bq8->ds);
            const float r = d4 * (sumi * ds8f.x - (8 * VDR_Q4_0_Q8_1_MMVQ / QI4_0) * ds8f.y);
            tmp[v] += r;
        }
    }
};

template <int NV>
struct VecDotMulti<block_q4_K, NV> {
    static __device__ __forceinline__ void accum(
        const block_q4_K * __restrict__ bx, const block_q8_1 * __restrict__ y,
        int y_stride, int iby_off, int iqs, int vec, vec_dot_q_cuda_t, float (&tmp)[NV]) {
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const int q8_sub = (iqs / 2) % 4;
        const int * q4 = (const int *)(bx->qs + 16 * bq8_offset + 4 * q8_sub);
        const int w0 = q4[0], w1 = q4[4];
        const int v0i[2] = {(w0 >> 0) & 0x0F0F0F0F, (w0 >> 4) & 0x0F0F0F0F};
        const int v1i[2] = {(w1 >> 0) & 0x0F0F0F0F, (w1 >> 4) & 0x0F0F0F0F};

        const uint16_t * scales = (const uint16_t *)bx->scales;
        uint16_t aux[2];
        const int j = bq8_offset / 2;
        if (j < 2) {
            aux[0] = scales[j + 0] & 0x3f3f;
            aux[1] = scales[j + 2] & 0x3f3f;
        } else {
            aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
            aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
        }
        const uint8_t * sc = (const uint8_t *)aux;
        const uint8_t * m  = sc + 2;
        const float2 dm4f = __half22float2(bx->dm);

#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const block_q8_1 * bq8 = &y[(vec + v) * y_stride + iby_off + bq8_offset];
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
#pragma unroll
            for (int i = 0; i < QR4_K; ++i) {
                const float d8 = __low2float(bq8[i].ds);
                const int * q8 = (const int *)bq8[i].qs + q8_sub;
                const int u0 = q8[0], u1 = q8[4];
                const int dot1 = __dp4a(v1i[i], u1, __dp4a(v0i[i], u0, 0));
                const int dot2 = __dp4a(0x01010101, u1, __dp4a(0x01010101, u0, 0));
                sumf_d += d8 * (dot1 * sc[i]);
                sumf_m += d8 * (dot2 * m[i]);
            }
            const float r = dm4f.x * sumf_d - dm4f.y * sumf_m;
            tmp[v] += r;
        }
    }
};

template <int NV>
struct VecDotMulti<block_q5_K, NV> {
    static __device__ __forceinline__ void accum(
        const block_q5_K * __restrict__ bx, const block_q8_1 * __restrict__ y,
        int y_stride, int iby_off, int iqs, int vec, vec_dot_q_cuda_t, float (&tmp)[NV]) {
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int q8_sub = (iqs / 2) % 4;
        const int * ql = (const int *)(bx->qs + 16 * bq8_offset + 4 * q8_sub);
        const int * qh = (const int *)(bx->qh + 4 * q8_sub);
        const int vl0 = ql[0], vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
        const int v0i[2] = {
            ((vl0 >> 0) & 0x0F0F0F0F) | (((vh0 >> 0) << 4) & 0x10101010),
            ((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 1) << 4) & 0x10101010),
        };
        const int v1i[2] = {
            ((vl1 >> 0) & 0x0F0F0F0F) | (((vh1 >> 0) << 4) & 0x10101010),
            ((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 1) << 4) & 0x10101010),
        };

        const uint16_t * scales = (const uint16_t *)bx->scales;
        uint16_t aux[2];
        const int j = bq8_offset / 2;
        if (j < 2) {
            aux[0] = scales[j + 0] & 0x3f3f;
            aux[1] = scales[j + 2] & 0x3f3f;
        } else {
            aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
            aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
        }
        const uint8_t * sc = (const uint8_t *)aux;
        const uint8_t * m  = sc + 2;
        const float2 dm5f = __half22float2(bx->dm);

#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const block_q8_1 * bq8 = &y[(vec + v) * y_stride + iby_off + bq8_offset];
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
#pragma unroll
            for (int i = 0; i < QR5_K; ++i) {
                const float d8 = __low2float(bq8[i].ds);
                const int * q8 = (const int *)bq8[i].qs + q8_sub;
                const int u0 = q8[0], u1 = q8[4];
                const int dot1 = __dp4a(v0i[i], u0, __dp4a(v1i[i], u1, 0));
                const int dot2 = __dp4a(0x01010101, u0, __dp4a(0x01010101, u1, 0));
                sumf_d += d8 * (dot1 * sc[i]);
                sumf_m += d8 * (dot2 * m[i]);
            }
            const float r = dm5f.x * sumf_d - dm5f.y * sumf_m;
            tmp[v] += r;
        }
    }
};

template <int NV>
struct VecDotMulti<block_q6_K, NV> {
    static __device__ __forceinline__ void accum(
        const block_q6_K * __restrict__ bx, const block_q8_1 * __restrict__ y,
        int y_stride, int iby_off, int iqs, int vec, vec_dot_q_cuda_t, float (&tmp)[NV]) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        const int vl = get_int_from_uint8(bx->ql, iqs);
        const int vh = get_int_from_uint8(bx->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
        // every 6-bit quant is 0..63, so subtracting 32 per byte never saturates: set each byte's top bit, subtract
        // (no borrow can cross a byte), flip the top bit back.  The same bytes as __vsubss4(q, 0x20202020).
        const int q0 = ((vl >> 0) & 0x0F0F0F0F) | (((vh >> 0) << 4) & 0x30303030);
        const int q1 = ((vl >> 4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030);
        const int vi[2] = {
            int(((unsigned(q0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u),
            int(((unsigned(q1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u),
        };
        const int sc[2] = {bx->scales[scale_offset + 0], bx->scales[scale_offset + 4]};
        const float d = __half2float(bx->d);
        const int q8_sub = iqs % QI8_1;

#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const block_q8_1 * bq8 = &y[(vec + v) * y_stride + iby_off + bq8_offset];
            float sumf = 0.0f;
#pragma unroll
            for (int i = 0; i < QR6_K; ++i) {
                const int u = get_int_from_int8_aligned(bq8[2 * i].qs, q8_sub);
                const float d8 = __low2float(bq8[2 * i].ds);
                sumf += d8 * (__dp4a(vi[i], u, 0) * sc[i]);
            }
            const float r = d * sumf;
            tmp[v] += r;
        }
    }
};
#endif

template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda, int NV>
static __global__ void mul_mat_vec_q(const void * __restrict__ vx, const void * __restrict__ vy, scalar_t * __restrict__ dst, const int ncols, const int nrows, const int nvecs, const int vec0) {
    const auto row = blockIdx.x*blockDim.y + threadIdx.y;
    const int vec = vec0 + blockIdx.y*NV;

    if (row >= nrows || vec + NV > nvecs) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    const int nrows_y = (ncols + 512 - 1) / 512 * 512;
    const int y_stride = nrows_y / QK8_1;


    // partial sum for each thread, per vector
    float tmp[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        tmp[v] = 0.0f;
    }

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (auto i = threadIdx.x / (qi/vdr); i < blocks_per_row; i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iqs  = vdr * (threadIdx.x % (qi/vdr)); // x block quant index when casting the quants to int
        const int iby_off = i * (qk/QK8_1);

#if defined(USE_ROCM)
        VecDotMulti<block_q_t, NV>::accum(&x[ibx], y, y_stride, iby_off, iqs, vec, vec_dot_q_cuda, tmp);
#else
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const int iby = (vec + v)*y_stride + iby_off; // y block index that aligns with ibx

            tmp[v] += vec_dot_q_cuda(&x[ibx], &y[iby], iqs);
        }
#endif
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int v = 0; v < NV; ++v) {
#pragma unroll
        for (int mask = WARP_SIZE/2; mask > 0; mask >>= 1) {
            tmp[v] += VLLM_SHFL_XOR_SYNC(tmp[v], mask);
        }

        if (threadIdx.x == 0) {
            dst[(vec + v)*nrows + row] = tmp[v];
        }
    }
}

#if defined(USE_ROCM)
// NV vectors (1 to 4), ROWS output rows per wave: ROWS independent chains of weight loads in flight per wave, each
// block unpacked once for the NV vectors.  Each row and vector accumulates the same blocks in the same order as
// mul_mat_vec_q and reduces with the same butterfly: outputs bit-identical, whatever the number of vectors.
template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda, int ROWS, int NV>
static __global__ void mul_mat_vec_q_rows(const void * __restrict__ vx, const void * __restrict__ vy, scalar_t * __restrict__ dst, const int ncols, const int nrows, const int vec) {
    const int row0 = (blockIdx.x*blockDim.y + threadIdx.y) * ROWS;
    if (row0 >= nrows) {
        return;
    }
    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    const int nrows_y = (ncols + 512 - 1) / 512 * 512;
    const int y_stride = nrows_y / QK8_1;

    float tmp[ROWS][NV];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            tmp[r][v] = 0.0f;
        }
    }
    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (auto i = threadIdx.x / (qi/vdr); i < blocks_per_row; i += blocks_per_warp) {
        const int iqs  = vdr * (threadIdx.x % (qi/vdr));
        const int iby_off = i * (qk/QK8_1);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            VecDotMulti<block_q_t, NV>::accum(&x[(row0 + r)*blocks_per_row + i], y, y_stride, iby_off, iqs, vec, vec_dot_q_cuda, tmp[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int v = 0; v < NV; ++v) {
#pragma unroll
            for (int mask = WARP_SIZE/2; mask > 0; mask >>= 1) {
                tmp[r][v] += VLLM_SHFL_XOR_SYNC(tmp[r][v], mask);
            }
            if (threadIdx.x == 0) {
                dst[(vec + v)*nrows + row0 + r] = tmp[r][v];
            }
        }
    }
}

// NV vectors (1 to 4), one row a block of KS waves: wave w takes the row's block groups w, w + KS, ... (the lanes of a
// group as in mul_mat_vec_q, each block unpacked once for the NV vectors), then the KS partial sums of every vector are
// added in wave order.  For short, wide projections (fewer than 1024 rows, 4096 columns or more), where one wave a row
// leaves a few hundred waves each walking a whole row.
template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda, int KS, int NV>
static __global__ void mul_mat_vec_q_ksplit(const void * __restrict__ vx, const void * __restrict__ vy, scalar_t * __restrict__ dst, const int ncols, const int nrows, const int vec) {
    __shared__ float part[KS][NV];
    const int row = blockIdx.x;
    const int w = threadIdx.y;
    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    const int nrows_y = (ncols + 512 - 1) / 512 * 512;
    const int y_stride = nrows_y / QK8_1;
    float tmp[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        tmp[v] = 0.0f;
    }
    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    for (int i = threadIdx.x / (qi/vdr) + w * blocks_per_warp; i < blocks_per_row; i += blocks_per_warp * KS) {
        const int iqs  = vdr * (threadIdx.x % (qi/vdr));
        const int iby_off = i * (qk/QK8_1);
        VecDotMulti<block_q_t, NV>::accum(&x[row*blocks_per_row + i], y, y_stride, iby_off, iqs, vec, vec_dot_q_cuda, tmp);
    }
#pragma unroll
    for (int v = 0; v < NV; ++v) {
#pragma unroll
        for (int mask = WARP_SIZE/2; mask > 0; mask >>= 1) {
            tmp[v] += VLLM_SHFL_XOR_SYNC(tmp[v], mask);
        }
        if (threadIdx.x == 0) {
            part[w][v] = tmp[v];
        }
    }
    __syncthreads();
    if (w == 0 && threadIdx.x < NV) {
        const int v = threadIdx.x;
        float sum = part[0][v];
#pragma unroll
        for (int j = 1; j < KS; ++j) {
            sum += part[j][v];
        }
        dst[(vec + v)*nrows + row] = sum;
    }
}

template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda, int NV>
static void mul_mat_vec_q_ksplit_launch(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int vec, const int ksplit, cudaStream_t stream) {
    const dim3 kdims(WARP_SIZE, ksplit, 1);
    if (ksplit == 2) {
        mul_mat_vec_q_ksplit<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 2, NV><<<nrows, kdims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec);
    } else if (ksplit == 4) {
        mul_mat_vec_q_ksplit<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 4, NV><<<nrows, kdims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec);
    } else {
        mul_mat_vec_q_ksplit<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 8, NV><<<nrows, kdims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec);
    }
}

// the split-K kernel's waves a row for this projection, or 0 when it does not apply.  KAILLM_GGUF_MMVQ_KSPLIT=1|2|4|8
// (1: off); default 8 at 8192 columns or more, else 4 (a 272 x 8192 Q8_0 projection, one vector: 19.0 us with one wave a
// row, 12.1 with 4, 11.3 with 8).
static int mmvq_ksplit_waves(const int ncols, const int nrows);

// KAILLM_GGUF_MMVQ_ROWS (rows per wave, 1|2|4) and KAILLM_GGUF_MMVQ_Y (waves per block, 1|2|4|8) for one vector on
// projections of 256 rows or more.  Default: 2 rows a wave on projections of 2048 rows or more whose input width is
// not a multiple of 2048, else 1 (measured on the 7900 XTX over every quantized 2-D tensor of two models: 3072 x 2304
// Q4_K-Q8_0 projections and a 201024 x 2304 output head 15-45 % faster, 2048-multiple widths level or slower).
static int mmvq_rocm_knob(const char * name, int dflt) {
    const char * env = std::getenv(name);
    const int e = env ? std::atoi(env) : 0;
    return (e == 1 || e == 2 || e == 4 || e == 8) ? e : dflt;
}

static int mmvq_ksplit_waves(const int ncols, const int nrows) {
    static const int ksplit_env = mmvq_rocm_knob("KAILLM_GGUF_MMVQ_KSPLIT", 0);
    const int ksplit = ksplit_env ? ksplit_env : (ncols >= 8192 ? 8 : 4);
    return (ksplit > 1 && nrows < 1024 && ncols >= 4096) ? ksplit : 0;
}

template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda, int NV>
static bool mul_mat_vec_q_rows_launch(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int vec, cudaStream_t stream) {
    static const int rows_env = [] {
        const int r = mmvq_rocm_knob("KAILLM_GGUF_MMVQ_ROWS", 0);
        return r > 4 ? 4 : r;
    }();
    static const int mmv_y = mmvq_rocm_knob("KAILLM_GGUF_MMVQ_Y", 4);
    if (const int ksplit = mmvq_ksplit_waves(ncols, nrows)) {
        mul_mat_vec_q_ksplit_launch<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, NV>(vx, vy, dst, ncols, nrows, vec, ksplit, stream);
        return true;
    }
    const int rows = rows_env ? rows_env : ((nrows >= 2048 && ncols % 2048 != 0) ? 2 : 1);
    if ((rows == 1 && mmv_y == 4) || nrows % (rows * mmv_y) != 0) {
        return false;
    }
    const dim3 block_nums(nrows / (rows * mmv_y), 1, 1);
    const dim3 block_dims(WARP_SIZE, mmv_y, 1);
    if (rows == 1) {
        mul_mat_vec_q_rows<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 1, NV>
            <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec);
    } else if (rows == 2) {
        mul_mat_vec_q_rows<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 2, NV>
            <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec);
    } else {
        mul_mat_vec_q_rows<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 4, NV>
            <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec);
    }
    return true;
}
#endif

#if defined(USE_ROCM)
// Q5_K for AMD RDNA: 4 lanes a 256-weight block (8 blocks a wave pass), lane l owning element positions 8l .. 8l + 7 of
// all 8 sub-blocks: one 8-byte load of the high bits, four 8-byte loads of the low nibbles, the 12 scale bytes and the
// super-block scales once, against mul_mat_vec_q's 16 lanes a block (high bits read 4 times, scales 16 times, 4-byte
// strided loads).  A lane sums its 8 sub-blocks in order (d8 * (dot * scale), d8 * (sum * min)), then d * sum_d -
// dmin * sum_m; the lanes of a row are added with the same butterfly.  Each of up to 4 vectors gets the same sums in
// the same order as alone (another order than mul_mat_vec_q: outputs equal to its at the rounding of the sums).
// QH false: Q4_K, the same block without the plane of high bits (144 bytes: scales, then the nibbles at byte 16).
template <typename scalar_t, int NV, bool QH = true>
static __global__ void mul_mat_vec_q5_K_rdna(const void * __restrict__ vx, const void * __restrict__ vy, scalar_t * __restrict__ dst, const int ncols, const int nrows, const int vec) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= nrows) {
        return;
    }
    const int lane = threadIdx.x, l = lane & 3, g = lane >> 2;
    const int blocks_per_row = ncols / QK_K;
    const int nrows_y = (ncols + 512 - 1) / 512 * 512;
    const int y_stride = nrows_y / QK8_1;
    constexpr int BYTES = QH ? int(sizeof(block_q5_K)) : int(sizeof(block_q4_K));
    constexpr int QS = QH ? 48 : 16;   // the nibbles' offset in the block
    const uint8_t * x = (const uint8_t *) vx + size_t(row) * blocks_per_row * BYTES;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    float tmp[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        tmp[v] = 0.0f;
    }
    for (int b = g; b < blocks_per_row; b += 8) {
        const uint8_t * base = x + size_t(b) * BYTES;
        uint2 qh = make_uint2(0u, 0u);
        if constexpr (QH) {
            qh = *reinterpret_cast<const uint2 *>(base + 16 + 8 * l);
        }
        uint2 qs[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qs[i] = *reinterpret_cast<const uint2 *>(base + QS + 32 * i + 8 * l);
        }
        const uint32_t s0 = *reinterpret_cast<const uint32_t *>(base + 4);
        const uint32_t s1 = *reinterpret_cast<const uint32_t *>(base + 8);
        const uint32_t s2 = *reinterpret_cast<const uint32_t *>(base + 12);
        const uint8_t sc8[12] = {
            uint8_t(s0), uint8_t(s0 >> 8), uint8_t(s0 >> 16), uint8_t(s0 >> 24),
            uint8_t(s1), uint8_t(s1 >> 8), uint8_t(s1 >> 16), uint8_t(s1 >> 24),
            uint8_t(s2), uint8_t(s2 >> 8), uint8_t(s2 >> 16), uint8_t(s2 >> 24)};
        const float2 dm = __half22float2(*reinterpret_cast<const half2 *>(base));
        float sum_d[NV], sum_m[NV];
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            sum_d[v] = 0.0f;
            sum_m[v] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int sc, mn;
            if (j < 4) {
                sc = sc8[j] & 63;
                mn = sc8[j + 4] & 63;
            } else {
                sc = (sc8[j + 4] & 0xF) | ((sc8[j - 4] >> 6) << 4);
                mn = (sc8[j + 4] >> 4) | ((sc8[j] >> 6) << 4);
            }
            const int sh = 4 * (j & 1);
            const int v0 = int(((qs[j >> 1].x >> sh) & 0x0F0F0F0Fu) | (((qh.x >> j) & 0x01010101u) << 4));
            const int v1 = int(((qs[j >> 1].y >> sh) & 0x0F0F0F0Fu) | (((qh.y >> j) & 0x01010101u) << 4));
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                const block_q8_1 * bq8 = &y[(vec + v) * y_stride + b * (QK_K / QK8_1) + j];
                const int * q8 = reinterpret_cast<const int *>(bq8->qs) + 2 * l;
                const int u0 = q8[0], u1 = q8[1];
                const float d8 = __low2float(bq8->ds);
                const int dot = __dp4a(v1, u1, __dp4a(v0, u0, 0));
                const int su = __dp4a(0x01010101, u1, __dp4a(0x01010101, u0, 0));
                sum_d[v] += d8 * float(dot * sc);
                sum_m[v] += d8 * float(su * mn);
            }
        }
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const float r = dm.x * sum_d[v] - dm.y * sum_m[v];
            tmp[v] += r;
        }
    }
#pragma unroll
    for (int v = 0; v < NV; ++v) {
#pragma unroll
        for (int mask = WARP_SIZE/2; mask > 0; mask >>= 1) {
            tmp[v] += VLLM_SHFL_XOR_SYNC(tmp[v], mask);
        }
        if (lane == 0) {
            dst[(vec + v)*nrows + row] = tmp[v];
        }
    }
}

// Q6_K for AMD RDNA in the same layout: 4 lanes a 256-weight block, lane l owning positions 8l .. 8l + 7 of the eight
// 32-weight groups (low nibbles at ql[64 h + {0, 32} + 8l], high bits at qh[32 h + 8l], one scale index l / 2 a half);
// the 6-bit values minus 32 by the same carry-free byte arithmetic as VecDotMulti<block_q6_K>.  Blocks are 210 bytes
// (2-byte aligned): 16-bit loads.  A lane sums its 8 groups in order (d8 * (dot * scale)), then d * sum.
__device__ __forceinline__ uint32_t q6k_load4(const uint8_t * p) {
    const uint16_t * h = reinterpret_cast<const uint16_t *>(p);
    return uint32_t(h[0]) | (uint32_t(h[1]) << 16);
}

template <typename scalar_t, int NV>
static __global__ void mul_mat_vec_q6_K_rdna(const void * __restrict__ vx, const void * __restrict__ vy, scalar_t * __restrict__ dst, const int ncols, const int nrows, const int vec) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= nrows) {
        return;
    }
    const int lane = threadIdx.x, l = lane & 3, g = lane >> 2;
    const int blocks_per_row = ncols / QK_K;
    const int nrows_y = (ncols + 512 - 1) / 512 * 512;
    const int y_stride = nrows_y / QK8_1;
    const block_q6_K * x = (const block_q6_K *) vx + size_t(row) * blocks_per_row;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    float tmp[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        tmp[v] = 0.0f;
    }
    for (int b = g; b < blocks_per_row; b += 8) {
        const block_q6_K * bx = x + b;
        const float d = __half2float(bx->d);
        float sumf[NV];
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            sumf[v] = 0.0f;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t * ql = bx->ql + 64 * h + 8 * l;
            const uint8_t * qh = bx->qh + 32 * h + 8 * l;
            const uint32_t la0 = q6k_load4(ql), la1 = q6k_load4(ql + 4);         // positions of groups 0 and 2
            const uint32_t lb0 = q6k_load4(ql + 32), lb1 = q6k_load4(ql + 36);   // groups 1 and 3
            const uint32_t h0 = q6k_load4(qh), h1 = q6k_load4(qh + 4);
            const int8_t * sc = bx->scales + 8 * h + (l >> 1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t lo0 = (k & 1) ? lb0 : la0, lo1 = (k & 1) ? lb1 : la1;
                const int nib = (k >> 1) * 4, hs = 2 * k;
                const uint32_t q0 = ((lo0 >> nib) & 0x0F0F0F0Fu) | (((h0 >> hs) & 0x03030303u) << 4);
                const uint32_t q1 = ((lo1 >> nib) & 0x0F0F0F0Fu) | (((h1 >> hs) & 0x03030303u) << 4);
                const int v0 = int(((q0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                const int v1 = int(((q1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                const int scale = sc[2 * k];
#pragma unroll
                for (int v = 0; v < NV; ++v) {
                    const block_q8_1 * bq8 = &y[(vec + v) * y_stride + b * (QK_K / QK8_1) + 4 * h + k];
                    const int * q8 = reinterpret_cast<const int *>(bq8->qs) + 2 * l;
                    const float d8 = __low2float(bq8->ds);
                    sumf[v] += d8 * float(__dp4a(v1, q8[1], __dp4a(v0, q8[0], 0)) * scale);
                }
            }
        }
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const float r = d * sumf[v];
            tmp[v] += r;
        }
    }
#pragma unroll
    for (int v = 0; v < NV; ++v) {
#pragma unroll
        for (int mask = WARP_SIZE/2; mask > 0; mask >>= 1) {
            tmp[v] += VLLM_SHFL_XOR_SYNC(tmp[v], mask);
        }
        if (lane == 0) {
            dst[(vec + v)*nrows + row] = tmp[v];
        }
    }
}

// KAILLM_GGUF_Q6K_RDNA=0: Q6_K through mul_mat_vec_q
static bool q6k_rdna_enabled() {
    static const int on = [] {
        const char * env = std::getenv("KAILLM_GGUF_Q6K_RDNA");
        return (env && env[0] == '0') ? 0 : 1;
    }();
    return on != 0;
}

template <typename scalar_t>
static void mul_mat_vec_q6_K_rdna_launch(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    const int mmv_y = 4;
    const dim3 block_nums((nrows + mmv_y - 1) / mmv_y, 1, 1);
    const dim3 block_dims(WARP_SIZE, mmv_y, 1);
    for (int vec0 = 0; vec0 < nvecs; vec0 += 4) {
        switch (nvecs - vec0) {
            case 1: mul_mat_vec_q6_K_rdna<scalar_t, 1><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec0); break;
            case 2: mul_mat_vec_q6_K_rdna<scalar_t, 2><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec0); break;
            case 3: mul_mat_vec_q6_K_rdna<scalar_t, 3><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec0); break;
            default: mul_mat_vec_q6_K_rdna<scalar_t, 4><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec0); break;
        }
    }
}

// KAILLM_GGUF_Q5K_RDNA=0: Q5_K through mul_mat_vec_q
static bool q5k_rdna_enabled() {
    static const int on = [] {
        const char * env = std::getenv("KAILLM_GGUF_Q5K_RDNA");
        return (env && env[0] == '0') ? 0 : 1;
    }();
    return on != 0;
}

template <typename scalar_t, bool QH = true>
static void mul_mat_vec_q5_K_rdna_launch(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    const int mmv_y = 4;
    const dim3 block_nums((nrows + mmv_y - 1) / mmv_y, 1, 1);
    const dim3 block_dims(WARP_SIZE, mmv_y, 1);
    for (int vec0 = 0; vec0 < nvecs; vec0 += 4) {
        switch (nvecs - vec0) {
            case 1: mul_mat_vec_q5_K_rdna<scalar_t, 1, QH><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec0); break;
            case 2: mul_mat_vec_q5_K_rdna<scalar_t, 2, QH><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec0); break;
            case 3: mul_mat_vec_q5_K_rdna<scalar_t, 3, QH><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec0); break;
            default: mul_mat_vec_q5_K_rdna<scalar_t, 4, QH><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, vec0); break;
        }
    }
}

// KAILLM_GGUF_Q4K_RDNA=0: Q4_K through mul_mat_vec_q
static bool q4k_rdna_enabled() {
    static const int on = [] {
        const char * env = std::getenv("KAILLM_GGUF_Q4K_RDNA");
        return (env && env[0] == '0') ? 0 : 1;
    }();
    return on != 0;
}
#endif

template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
static void mul_mat_vec_q_launch(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
#if defined(USE_ROCM)
    // 4 waves/CTA for nrows >= 128 reduces SPI workgroup dispatch 4x and shares q8_1 activations in L0 across 4 rows;
    // keep NV = 1 on narrow projections (nrows < 256) so all nvecs spread across CUs instead of starving.
    const int mmv_y = (nrows >= 128) ? 4 : GGML_CUDA_MMV_Y;
    const int block_num_y = (nrows + mmv_y - 1) / mmv_y;
    const dim3 block_dims(WARP_SIZE, mmv_y, 1);
    if (nrows < 256) {
        const dim3 block_nums(block_num_y, nvecs, 1);
        mul_mat_vec_q<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 1>
            <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, nvecs, 0);
        return;
    }
    const dim3 block_nums(block_num_y, 1, 1);
    for (int vec0 = 0; vec0 < nvecs; vec0 += 4) {
        switch (nvecs - vec0) {
            case 1:
                if (mul_mat_vec_q_rows_launch<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 1>(vx, vy, dst, ncols, nrows, vec0, stream)) {
                    break;
                }
                mul_mat_vec_q<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 1>
                    <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, nvecs, vec0);
                break;
            case 2:
                if (mul_mat_vec_q_rows_launch<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 2>(vx, vy, dst, ncols, nrows, vec0, stream)) {
                    break;
                }
                mul_mat_vec_q<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 2>
                    <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, nvecs, vec0);
                break;
            case 3:
                if (mul_mat_vec_q_rows_launch<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 3>(vx, vy, dst, ncols, nrows, vec0, stream)) {
                    break;
                }
                mul_mat_vec_q<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 3>
                    <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, nvecs, vec0);
                break;
            default:
                if (mul_mat_vec_q_rows_launch<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 4>(vx, vy, dst, ncols, nrows, vec0, stream)) {
                    break;
                }
                mul_mat_vec_q<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 4>
                    <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, nvecs, vec0);
                break;
        }
    }
#else
    const int block_num_y = (nrows + GGML_CUDA_MMV_Y - 1) / GGML_CUDA_MMV_Y;
    const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
    const dim3 block_nums(block_num_y, nvecs, 1);
    mul_mat_vec_q<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 1>
        <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, ncols, nrows, nvecs, 0);
#endif
}

template<typename scalar_t>
static void mul_mat_vec_q4_0_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_q4_1_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK4_0, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_q5_0_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_q5_1_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_q8_0_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_q2_K_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_q3_K_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_q4_K_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
#if defined(USE_ROCM)
    if (q4k_rdna_enabled() && (ncols / QK_K) % 8 == 0) {   // as Q5_K: by the matrix alone, whole 8-block passes
        mul_mat_vec_q5_K_rdna_launch<scalar_t, false>(vx, vy, dst, ncols, nrows, nvecs, stream);
        return;
    }
#endif
    mul_mat_vec_q_launch<scalar_t, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_q5_K_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
#if defined(USE_ROCM)
    // rows of a whole number of 8-block passes (2048, 4096, ... columns): a 2304-wide row (9 blocks) leaves the second
    // pass 1/8 full and mul_mat_vec_q's 2 rows a wave are faster there.  The choice depends on the matrix alone, never
    // on the number of vectors: the two kernels sum in different orders, and a row's result must not depend on the
    // batch it is in.
    if (q5k_rdna_enabled() && (ncols / QK_K) % 8 == 0) {
        mul_mat_vec_q5_K_rdna_launch<scalar_t>(vx, vy, dst, ncols, nrows, nvecs, stream);
        return;
    }
#endif
    mul_mat_vec_q_launch<scalar_t, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_q6_K_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
#if defined(USE_ROCM)
    if (q6k_rdna_enabled() && (ncols / QK_K) % 8 == 0) {   // as Q5_K: by the matrix alone
        mul_mat_vec_q6_K_rdna_launch<scalar_t>(vx, vy, dst, ncols, nrows, nvecs, stream);
        return;
    }
#endif
    mul_mat_vec_q_launch<scalar_t, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_iq2_xxs_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK_K, QI2_XXS, block_iq2_xxs, 1, vec_dot_iq2_xxs_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_iq2_xs_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK_K, QI2_XS, block_iq2_xs, 1, vec_dot_iq2_xs_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_iq2_s_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK_K, QI2_S, block_iq2_s, 1, vec_dot_iq2_s_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_iq3_xxs_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK_K, QI3_XXS, block_iq3_xxs, 1, vec_dot_iq3_xxs_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_iq1_s_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK_K, QI1_S, block_iq1_s, 1, vec_dot_iq1_s_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_iq1_m_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK_K, QI1_M, block_iq1_m, 1, vec_dot_iq1_m_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_iq4_nl_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK4_NL, QI4_NL, block_iq4_nl, VDR_Q4_0_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_iq4_xs_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK_K, QI4_XS, block_iq4_xs, 1, vec_dot_iq4_xs_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

template<typename scalar_t>
static void mul_mat_vec_iq3_s_q8_1_cuda(const void * vx, const void * vy, scalar_t * dst, const int ncols, const int nrows, const int nvecs, cudaStream_t stream) {
    mul_mat_vec_q_launch<scalar_t, QK_K, QI3_XS, block_iq3_s, 1, vec_dot_iq3_s_q8_1>(vx, vy, dst, ncols, nrows, nvecs, stream);
}

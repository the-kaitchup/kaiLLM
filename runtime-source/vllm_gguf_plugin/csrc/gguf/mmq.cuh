// copied from https://github.com/ggerganov/llama.cpp/blob/b2899/ggml-cuda/mmq.cu
template <typename scalar_t, int qk, int qr, int qi, bool need_sum, typename block_q_t, int mmq_x, int mmq_y, int nwarps,
              allocate_tiles_cuda_t allocate_tiles, load_tiles_cuda_t load_tiles, int vdr, vec_dot_q_mul_mat_cuda_t vec_dot>
static __device__ __forceinline__ void mul_mat_q(
    const void * __restrict__ vx, const void * __restrict__ vy, scalar_t * __restrict__ dst,
    const int ncols_x, const int nrows_x, const int ncols_y, const int nrows_y, const int nrows_dst) {

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    const int blocks_per_row_x = ncols_x / qk;
    const int blocks_per_col_y = nrows_y / QK8_1;
    const int blocks_per_warp = WARP_SIZE_GGUF / qi;

    const int & ncols_dst = ncols_y;

    const auto row_dst_0 = blockIdx.x*mmq_y;
    const int & row_x_0 = row_dst_0;

    const auto col_dst_0 = blockIdx.y*mmq_x;
    const int & col_y_0 = col_dst_0;

    int   * tile_x_ql = nullptr;
    half2 * tile_x_dm = nullptr;
    int   * tile_x_qh = nullptr;
    int   * tile_x_sc = nullptr;

    allocate_tiles(&tile_x_ql, &tile_x_dm, &tile_x_qh, &tile_x_sc);

    __shared__ int    tile_y_qs[mmq_x * WARP_SIZE_GGUF];
    __shared__ half2  tile_y_ds[mmq_x * WARP_SIZE_GGUF/QI8_1];

    float sum[mmq_y/WARP_SIZE_GGUF][mmq_x/nwarps] = {{0.0f}};

    for (int ib0 = 0; ib0 < blocks_per_row_x; ib0 += blocks_per_warp) {

        load_tiles(x + row_x_0*blocks_per_row_x + ib0, tile_x_ql, tile_x_dm, tile_x_qh, tile_x_sc,
                   threadIdx.y, nrows_x-row_x_0-1, threadIdx.x, blocks_per_row_x);

#pragma unroll
        for (int ir = 0; ir < qr && ib0 + ir * blocks_per_warp/qr < blocks_per_row_x; ++ir) {
            const auto kqs = ir*WARP_SIZE_GGUF + threadIdx.x;
            const int kbxd = kqs / QI8_1;

#pragma unroll
            for (int i = 0; i < mmq_x; i += nwarps) {
                const int col_y_eff = min(col_y_0 + threadIdx.y + i, ncols_y-1); // to prevent out-of-bounds memory accesses
                const block_q8_1 * by0 = &y[col_y_eff*blocks_per_col_y + ib0 * (qk/QK8_1) + kbxd];
                const int index_y = (threadIdx.y + i) * WARP_SIZE_GGUF + kqs % WARP_SIZE_GGUF;
                tile_y_qs[index_y] = get_int_from_int8_aligned(by0->qs, threadIdx.x % QI8_1);
            }

#pragma unroll
            for (int ids0 = 0; ids0 < mmq_x; ids0 += nwarps * QI8_1) {
                const int ids = (ids0 + threadIdx.y * QI8_1 + threadIdx.x / (WARP_SIZE_GGUF/QI8_1)) % mmq_x;
                const auto kby = threadIdx.x % (WARP_SIZE_GGUF/QI8_1);
                const int col_y_eff = min(col_y_0 + ids, ncols_y-1);

                // if the sum is not needed it's faster to transform the scale to f32 ahead of time
                const half2 * dsi_src = &y[col_y_eff*blocks_per_col_y + ib0 * (qk/QK8_1) + ir*(WARP_SIZE_GGUF/QI8_1) + kby].ds;
                half2       * dsi_dst = &tile_y_ds[ids * (WARP_SIZE_GGUF/QI8_1) + kby];
                if (need_sum) {
                    *dsi_dst = *dsi_src;
                } else {
                    float * dfi_dst = (float *) dsi_dst;
                    *dfi_dst = __low2float(*dsi_src);
                }
            }

            __syncthreads();

// #pragma unroll // unrolling this loop causes too much register pressure
            for (int k = ir*WARP_SIZE_GGUF/qr; k < (ir+1)*WARP_SIZE_GGUF/qr; k += vdr) {
#pragma unroll
                for (int j = 0; j < mmq_x; j += nwarps) {
#pragma unroll
                    for (int i = 0; i < mmq_y; i += WARP_SIZE_GGUF) {
                        sum[i/WARP_SIZE_GGUF][j/nwarps] += vec_dot(
                            tile_x_ql, tile_x_dm, tile_x_qh, tile_x_sc, tile_y_qs, tile_y_ds,
                            threadIdx.x + i, threadIdx.y + j, k);
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < mmq_x; j += nwarps) {
        const auto col_dst = col_dst_0 + j + threadIdx.y;
        if (col_dst >= ncols_dst) {
            return;
        }

#pragma unroll
        for (int i = 0; i < mmq_y; i += WARP_SIZE_GGUF) {
            const auto row_dst = row_dst_0 + threadIdx.x + i;
            if (row_dst >= nrows_dst) {
                continue;
            }
            dst[col_dst*nrows_dst + row_dst] = sum[i/WARP_SIZE_GGUF][j/nwarps];
        }
    }
}

#if defined(USE_ROCM)
#define KAILLM_DEFINE_MMQ_LAUNCHER(NAME, QK, QR, QI, NEED_SUM, BLOCK_T, ALLOC_FN, LOAD_FN, VDR, VEC_DOT) \
template<typename scalar_t, int mmq_x, bool need_check> static __global__ void \
__launch_bounds__(WARP_SIZE_GGUF*8, 2) \
mul_mat_##NAME( \
    const void * __restrict__ vx, const void * __restrict__ vy, scalar_t * __restrict__ dst, \
    const int ncols_x, const int nrows_x, const int ncols_y, const int nrows_y, const int nrows_dst) { \
    mul_mat_q<scalar_t, QK, QR, QI, NEED_SUM, BLOCK_T, mmq_x, 128, 8, ALLOC_FN<128>, \
        LOAD_FN<128, 8, need_check>, VDR, VEC_DOT> \
        (vx, vy, dst, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst); \
} \
template<typename scalar_t> \
static void ggml_mul_mat_##NAME##_q8_1_cuda( \
    const void * vx, const void * vy, scalar_t * dst, const int ncols_x, const int nrows_x, \
    const int ncols_y, const int nrows_y, const int nrows_dst, cudaStream_t stream) { \
    constexpr int mmq_x = 64; \
    constexpr int mmq_y = 128; \
    constexpr int nwarps = 8; \
    const dim3 block_nums((nrows_x + mmq_y - 1) / mmq_y, (ncols_y + mmq_x - 1) / mmq_x, 1); \
    const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1); \
    if (nrows_x % mmq_y == 0) { \
        mul_mat_##NAME<scalar_t, mmq_x, false><<<block_nums, block_dims, 0, stream>>> \
            (vx, vy, dst, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst); \
    } else { \
        mul_mat_##NAME<scalar_t, mmq_x, true><<<block_nums, block_dims, 0, stream>>> \
            (vx, vy, dst, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst); \
    } \
}
#else
// Adaptive MMQ_X tile width on CUDA: reads quantized weights from HBM once per
// 4/8/16/32 batch columns instead of re-reading weights 2x at B=8 or 4x at B=16.
#define KAILLM_DEFINE_MMQ_LAUNCHER(NAME, QK, QR, QI, NEED_SUM, BLOCK_T, ALLOC_FN, LOAD_FN, VDR, VEC_DOT) \
template<typename scalar_t, int mmq_x, bool need_check> static __global__ void \
mul_mat_##NAME( \
    const void * __restrict__ vx, const void * __restrict__ vy, scalar_t * __restrict__ dst, \
    const int ncols_x, const int nrows_x, const int ncols_y, const int nrows_y, const int nrows_dst) { \
    mul_mat_q<scalar_t, QK, QR, QI, NEED_SUM, BLOCK_T, mmq_x, 32, 4, ALLOC_FN<32>, \
        LOAD_FN<32, 4, need_check>, VDR, VEC_DOT> \
        (vx, vy, dst, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst); \
} \
template<typename scalar_t, int mmq_x> \
static inline void launch_mmq_##NAME##_x( \
    const void * vx, const void * vy, scalar_t * dst, const int ncols_x, const int nrows_x, \
    const int ncols_y, const int nrows_y, const int nrows_dst, cudaStream_t stream) { \
    constexpr int mmq_y = 32; \
    constexpr int nwarps = 4; \
    const dim3 block_nums((nrows_x + mmq_y - 1) / mmq_y, (ncols_y + mmq_x - 1) / mmq_x, 1); \
    const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1); \
    if (nrows_x % mmq_y == 0) { \
        mul_mat_##NAME<scalar_t, mmq_x, false><<<block_nums, block_dims, 0, stream>>> \
            (vx, vy, dst, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst); \
    } else { \
        mul_mat_##NAME<scalar_t, mmq_x, true><<<block_nums, block_dims, 0, stream>>> \
            (vx, vy, dst, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst); \
    } \
} \
template<typename scalar_t> \
static void ggml_mul_mat_##NAME##_q8_1_cuda( \
    const void * vx, const void * vy, scalar_t * dst, const int ncols_x, const int nrows_x, \
    const int ncols_y, const int nrows_y, const int nrows_dst, cudaStream_t stream) { \
    if (ncols_y <= 4) { \
        launch_mmq_##NAME##_x<scalar_t, 4>(vx, vy, dst, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, stream); \
    } else if (ncols_y <= 8) { \
        launch_mmq_##NAME##_x<scalar_t, 8>(vx, vy, dst, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, stream); \
    } else if (ncols_y <= 16) { \
        launch_mmq_##NAME##_x<scalar_t, 16>(vx, vy, dst, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, stream); \
    } else { \
        launch_mmq_##NAME##_x<scalar_t, 32>(vx, vy, dst, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, stream); \
    } \
}
#endif

KAILLM_DEFINE_MMQ_LAUNCHER(q4_0, QK4_0, QR4_0, QI4_0, true,  block_q4_0, allocate_tiles_q4_0, load_tiles_q4_0, VDR_Q4_0_Q8_1_MMQ, vec_dot_q4_0_q8_1_mul_mat)
KAILLM_DEFINE_MMQ_LAUNCHER(q4_1, QK4_1, QR4_1, QI4_1, true,  block_q4_1, allocate_tiles_q4_1, load_tiles_q4_1, VDR_Q4_1_Q8_1_MMQ, vec_dot_q4_1_q8_1_mul_mat)
KAILLM_DEFINE_MMQ_LAUNCHER(q5_0, QK5_0, QR5_0, QI5_0, false, block_q5_0, allocate_tiles_q5_0, load_tiles_q5_0, VDR_Q5_0_Q8_1_MMQ, vec_dot_q5_0_q8_1_mul_mat)
KAILLM_DEFINE_MMQ_LAUNCHER(q5_1, QK5_1, QR5_1, QI5_1, true,  block_q5_1, allocate_tiles_q5_1, load_tiles_q5_1, VDR_Q5_1_Q8_1_MMQ, vec_dot_q5_1_q8_1_mul_mat)
KAILLM_DEFINE_MMQ_LAUNCHER(q8_0, QK8_0, QR8_0, QI8_0, false, block_q8_0, allocate_tiles_q8_0, load_tiles_q8_0, VDR_Q8_0_Q8_1_MMQ, vec_dot_q8_0_q8_1_mul_mat)
KAILLM_DEFINE_MMQ_LAUNCHER(q2_K, QK_K,  QR2_K, QI2_K, false, block_q2_K, allocate_tiles_q2_K, load_tiles_q2_K, VDR_Q2_K_Q8_1_MMQ, vec_dot_q2_K_q8_1_mul_mat)
KAILLM_DEFINE_MMQ_LAUNCHER(q3_K, QK_K,  QR3_K, QI3_K, false, block_q3_K, allocate_tiles_q3_K, load_tiles_q3_K, VDR_Q3_K_Q8_1_MMQ, vec_dot_q3_K_q8_1_mul_mat)
KAILLM_DEFINE_MMQ_LAUNCHER(q4_K, QK_K,  QR4_K, QI4_K, true,  block_q4_K, allocate_tiles_q4_K, load_tiles_q4_K, VDR_Q4_K_Q8_1_MMQ, vec_dot_q4_K_q8_1_mul_mat)
KAILLM_DEFINE_MMQ_LAUNCHER(q5_K, QK_K,  QR5_K, QI5_K, true,  block_q5_K, allocate_tiles_q5_K, load_tiles_q5_K, VDR_Q5_K_Q8_1_MMQ, vec_dot_q5_K_q8_1_mul_mat)
KAILLM_DEFINE_MMQ_LAUNCHER(q6_K, QK_K,  QR6_K, QI6_K, false, block_q6_K, allocate_tiles_q6_K, load_tiles_q6_K, VDR_Q6_K_Q8_1_MMQ, vec_dot_q6_K_q8_1_mul_mat)

#undef KAILLM_DEFINE_MMQ_LAUNCHER

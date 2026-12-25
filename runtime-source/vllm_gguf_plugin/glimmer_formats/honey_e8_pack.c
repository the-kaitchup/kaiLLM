/*
 * honey_e8_pack.c — Portable C99 (+ optional OpenMP) lossless fixed-width
 * enumerative E8 x E8 spherical-shell rank/unrank codec for Honey 30B (Milk Labs).
 *
 * Codec version: honey-e8xe8-v1
 * Supports exact per-family fixed widths b_tot in {46..56} bits per 16D vector:
 *   code = g_idx * (S_16(M) - 1) + rank_16(q1, q2)   in [0, 2^b_tot - 1]
 * where q1, q2 in Z^8 store 2*p1, 2*p2 (signed half-integer E8 coordinates):
 *   - each 8D half has all-even (coset 0) or all-odd (coset 1) entries
 *   - sum(q) == 0 (mod 4)
 *   - m1 = ||q1||^2 / 8, m2 = ||q2||^2 / 8, with 1 <= m1 + m2 <= M = max_r2 / 2
 *   - 0 <= g_idx < K_g
 *
 * Compile (Linux):  gcc -O3 -fopenmp -shared -fPIC mini3/honey_e8_pack.c -o mini3/libhoney_e8_pack.so
 * Compile (macOS):  clang -O3 -shared -fPIC mini3/honey_e8_pack.c -o mini3/libhoney_e8_pack.dylib
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_M      64
#define MAX_SQ     (8 * MAX_M)   /* 512 >= 4 * 114 = 456 */
#define MAX_COORD  22            /* 22^2 = 484 > 456 */

/* Exact DP table: dp[coset][len][sum_sq][sum_mod4] */
static uint64_t DP[2][9][MAX_SQ + 1][4];
static uint64_t N8[MAX_M + 1];
static uint64_t N16[MAX_M + 1];
static uint64_t S16[MAX_M + 1];
static uint64_t SPLIT_CUM[MAX_M + 1][MAX_M + 2]; /* SPLIT_CUM[m][k] = sum_{j=0}^{k-1} N8[j]*N8[m-j] */
static int TABLES_READY = 0;

void honey_e8_init_tables(void) {
    if (TABLES_READY) return;
    memset(DP, 0, sizeof(DP));
    DP[0][0][0][0] = 1ULL;
    DP[1][0][0][0] = 1ULL;

    for (int coset = 0; coset < 2; ++coset) {
        int start_v = (coset == 0) ? -MAX_COORD : -(MAX_COORD - 1);
        for (int len = 1; len <= 8; ++len) {
            for (int v = start_v; v <= MAX_COORD; v += 2) {
                int v2 = v * v;
                if (v2 > MAX_SQ) continue;
                int v_mod = v & 3;
                for (int sq = v2; sq <= MAX_SQ; ++sq) {
                    int prev_sq = sq - v2;
                    for (int r = 0; r < 4; ++r) {
                        int prev_r = (r - v_mod) & 3;
                        DP[coset][len][sq][r] += DP[coset][len - 1][prev_sq][prev_r];
                    }
                }
            }
        }
    }

    N8[0] = 1ULL;
    for (int m = 1; m <= MAX_M; ++m) {
        N8[m] = DP[0][8][8 * m][0] + DP[1][8][8 * m][0];
    }

    for (int m = 0; m <= MAX_M; ++m) {
        uint64_t acc = 0ULL;
        SPLIT_CUM[m][0] = 0ULL;
        for (int k = 0; k <= m; ++k) {
            acc += N8[k] * N8[m - k];
            SPLIT_CUM[m][k + 1] = acc;
        }
        N16[m] = acc;
        S16[m] = (m == 0) ? N16[0] : (S16[m - 1] + N16[m]);
    }
    TABLES_READY = 1;
}

uint64_t honey_e8_get_n8(int m) {
    honey_e8_init_tables();
    return (m >= 0 && m <= MAX_M) ? N8[m] : 0ULL;
}

uint64_t honey_e8_get_n16(int m) {
    honey_e8_init_tables();
    return (m >= 0 && m <= MAX_M) ? N16[m] : 0ULL;
}

uint64_t honey_e8_get_s16(int m) {
    honey_e8_init_tables();
    return (m >= 0 && m <= MAX_M) ? S16[m] : 0ULL;
}

/* Validate & rank one 8D E8 vector q = 2*p into [0, N8[m] - 1]. Returns 0 on OK, <0 on invalid input. */
static inline int rank_e8_8d(const int8_t *q, int *out_m, uint64_t *out_rank) {
    int parity = q[0] & 1;
    int sum = 0;
    int sq = 0;
    for (int i = 0; i < 8; ++i) {
        int v = (int)q[i];
        if ((v & 1) != parity) return -2; /* mixed even/odd coset */
        sum += v;
        sq += v * v;
    }
    if ((sum & 3) != 0) return -3;        /* E8 mod-4 parity violation */
    if ((sq & 7) != 0) return -4;         /* norm^2 not multiple of 8 */
    int m = sq >> 3;
    if (m > MAX_M) return -5;
    *out_m = m;
    if (m == 0) {
        *out_rank = 0ULL;
        return 0;
    }

    uint64_t rank = (parity == 1) ? DP[0][8][sq][0] : 0ULL;
    int rem_sq = sq;
    int rem_mod = 0;
    int start_v = (parity == 0) ? -MAX_COORD : -(MAX_COORD - 1);

    for (int i = 0; i < 8; ++i) {
        int len_after = 7 - i;
        int qi = (int)q[i];
        for (int v = start_v; v < qi; v += 2) {
            int v2 = v * v;
            if (v2 <= rem_sq) {
                rank += DP[parity][len_after][rem_sq - v2][(rem_mod - v) & 3];
            }
        }
        rem_sq -= qi * qi;
        rem_mod = (rem_mod - qi) & 3;
    }
    *out_rank = rank;
    return 0;
}

/* Exact inverse: unrank idx in [0, N8[m] - 1] back into q[0..7]. */
static inline void unrank_e8_8d(int m, uint64_t idx, int8_t *q) {
    if (m == 0) {
        for (int i = 0; i < 8; ++i) q[i] = 0;
        return;
    }
    int sq = m << 3;
    int parity = 0;
    uint64_t even_cnt = DP[0][8][sq][0];
    if (idx >= even_cnt) {
        parity = 1;
        idx -= even_cnt;
    }
    int rem_sq = sq;
    int rem_mod = 0;
    int start_v = (parity == 0) ? -MAX_COORD : -(MAX_COORD - 1);

    for (int i = 0; i < 8; ++i) {
        int len_after = 7 - i;
        for (int v = start_v; v <= MAX_COORD; v += 2) {
            int v2 = v * v;
            if (v2 > rem_sq) continue;
            uint64_t cnt = DP[parity][len_after][rem_sq - v2][(rem_mod - v) & 3];
            if (idx < cnt) {
                q[i] = (int8_t)v;
                rem_sq -= v2;
                rem_mod = (rem_mod - v) & 3;
                break;
            }
            idx -= cnt;
        }
    }
}

/* Rank one 16D (q1, q2, g_idx) into a b_tot-bit code. Returns 0 on OK, <0 on invalid input. */
int honey_e8_rank_one_16d(
    const int8_t *q16,
    uint8_t g_idx,
    int k_g,
    int max_r2,
    int b_tot,
    uint64_t *out_code
) {
    honey_e8_init_tables();
    if ((int)g_idx >= k_g) return -1;
    int M = max_r2 >> 1;
    int m1 = 0, m2 = 0;
    uint64_t r1 = 0ULL, r2 = 0ULL;
    int rc = rank_e8_8d(q16, &m1, &r1);
    if (rc != 0) return rc;
    rc = rank_e8_8d(q16 + 8, &m2, &r2);
    if (rc != 0) return rc;
    int m = m1 + m2;
    if (m < 1 || m > M) return -5;

    uint64_t shell_off = S16[m - 1] - 1ULL;
    uint64_t split_off = SPLIT_CUM[m][m1];
    uint64_t rank16 = shell_off + split_off + r1 * N8[m2] + r2;
    uint64_t n_shapes = S16[M] - 1ULL;
    uint64_t code = (uint64_t)g_idx * n_shapes + rank16;
    if (b_tot < 64 && code >= (1ULL << b_tot)) return -6;
    *out_code = code;
    return 0;
}

/* Exact inverse: unrank a b_tot-bit code back into q16[0..15] and g_idx. */
int honey_e8_unrank_one_16d(
    uint64_t code,
    int k_g,
    int max_r2,
    int8_t *q16,
    uint8_t *out_g_idx
) {
    honey_e8_init_tables();
    int M = max_r2 >> 1;
    uint64_t n_shapes = S16[M] - 1ULL;
    uint64_t g = code / n_shapes;
    if ((int)g >= k_g) return -1;
    uint64_t rem = code - g * n_shapes;
    *out_g_idx = (uint8_t)g;

    /* Binary search m in [1, M] such that S16[m-1]-1 <= rem < S16[m]-1 */
    int lo = 1, hi = M;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (rem < S16[mid] - 1ULL) hi = mid;
        else lo = mid + 1;
    }
    int m = lo;
    rem -= (S16[m - 1] - 1ULL);

    /* Binary search m1 in [0, m] such that SPLIT_CUM[m][m1] <= rem < SPLIT_CUM[m][m1+1] */
    lo = 0; hi = m;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (rem < SPLIT_CUM[m][mid + 1]) hi = mid;
        else lo = mid + 1;
    }
    int m1 = lo;
    int m2 = m - m1;
    rem -= SPLIT_CUM[m][m1];

    uint64_t n8_m2 = N8[m2];
    uint64_t r1 = rem / n8_m2;
    uint64_t r2 = rem - r1 * n8_m2;
    unrank_e8_8d(m1, r1, q16);
    unrank_e8_8d(m2, r2, q16 + 8);
    return 0;
}

/* Pack 8 fixed-width b_tot-bit codes into exactly b_tot bytes (little-endian bitstream). */
static inline void pack_8_codes(const uint64_t codes[8], int b_tot, uint8_t *dst) {
    memset(dst, 0, (size_t)b_tot);
    int bit_pos = 0;
    for (int i = 0; i < 8; ++i) {
        uint64_t val = codes[i];
        int byte_off = bit_pos >> 3;
        int bit_off = bit_pos & 7;
        int rem_bits = b_tot;
        if (bit_off != 0) {
            dst[byte_off] |= (uint8_t)((val << bit_off) & 0xFFU);
            int taken = 8 - bit_off;
            val >>= taken;
            rem_bits -= taken;
            byte_off++;
        }
        while (rem_bits >= 8) {
            dst[byte_off++] = (uint8_t)(val & 0xFFU);
            val >>= 8;
            rem_bits -= 8;
        }
        if (rem_bits > 0) {
            dst[byte_off] |= (uint8_t)(val & ((1ULL << rem_bits) - 1ULL));
        }
        bit_pos += b_tot;
    }
}

/* Unpack 8 fixed-width b_tot-bit codes from exactly b_tot bytes. */
static inline void unpack_8_codes(const uint8_t *src, int b_tot, uint64_t codes[8]) {
    const uint64_t mask = (b_tot == 64) ? ~0ULL : ((1ULL << b_tot) - 1ULL);
    int bit_pos = 0;
    for (int i = 0; i < 8; ++i) {
        int byte_off = bit_pos >> 3;
        int bit_off = bit_pos & 7;
        int n_bytes = (bit_off + b_tot + 7) >> 3;
        uint64_t acc = 0ULL;
        for (int b = 0; b < n_bytes && b < 8; ++b) {
            acc |= ((uint64_t)src[byte_off + b]) << (8 * b);
        }
        uint64_t val = acc >> bit_off;
        if (n_bytes == 9) {
            val |= ((uint64_t)src[byte_off + 8]) << (64 - bit_off);
        }
        codes[i] = val & mask;
        bit_pos += b_tot;
    }
}

/* Parallel batch pack: n_vecs 16D vectors -> ceil(n_vecs * b_tot / 8) bytes. Returns 0 on OK, <0 on error. */
int honey_e8_pack_batch(
    const int8_t *p2_in,
    const uint8_t *g_in,
    int64_t n_vecs,
    int k_g,
    int max_r2,
    int b_tot,
    uint8_t *packed_out
) {
    honey_e8_init_tables();
    int64_t n_groups = n_vecs >> 3;
    int err = 0;

    #pragma omp parallel for schedule(static) reduction(min:err)
    for (int64_t grp = 0; grp < n_groups; ++grp) {
        uint64_t codes[8];
        int local_err = 0;
        int64_t base = grp << 3;
        for (int i = 0; i < 8; ++i) {
            int rc = honey_e8_rank_one_16d(
                p2_in + (base + i) * 16,
                g_in[base + i],
                k_g, max_r2, b_tot, &codes[i]
            );
            if (rc != 0) { local_err = rc; break; }
        }
        if (local_err != 0) {
            err = local_err;
        } else {
            pack_8_codes(codes, b_tot, packed_out + grp * (int64_t)b_tot);
        }
    }
    if (err != 0) return err;

    /* Tail (< 8 vectors) */
    int64_t tail_start = n_groups << 3;
    int64_t tail = n_vecs - tail_start;
    if (tail > 0) {
        uint64_t codes[8] = {0};
        uint8_t tmp[64];
        for (int64_t i = 0; i < tail; ++i) {
            int rc = honey_e8_rank_one_16d(
                p2_in + (tail_start + i) * 16,
                g_in[tail_start + i],
                k_g, max_r2, b_tot, &codes[i]
            );
            if (rc != 0) return rc;
        }
        pack_8_codes(codes, b_tot, tmp);
        int64_t tail_bytes = (tail * b_tot + 7) >> 3;
        memcpy(packed_out + n_groups * (int64_t)b_tot, tmp, (size_t)tail_bytes);
    }
    return 0;
}

/* Parallel batch unpack: ceil(n_vecs * b_tot / 8) bytes -> p2_out [n_vecs*16], g_out [n_vecs]. */
int honey_e8_unpack_batch(
    const uint8_t *packed_in,
    int64_t n_vecs,
    int k_g,
    int max_r2,
    int b_tot,
    int8_t *p2_out,
    uint8_t *g_out
) {
    honey_e8_init_tables();
    int64_t n_groups = n_vecs >> 3;
    int err = 0;

    #pragma omp parallel for schedule(static) reduction(min:err)
    for (int64_t grp = 0; grp < n_groups; ++grp) {
        uint64_t codes[8];
        unpack_8_codes(packed_in + grp * (int64_t)b_tot, b_tot, codes);
        int64_t base = grp << 3;
        for (int i = 0; i < 8; ++i) {
            int rc = honey_e8_unrank_one_16d(
                codes[i], k_g, max_r2,
                p2_out + (base + i) * 16,
                g_out + (base + i)
            );
            if (rc != 0) { err = rc; break; }
        }
    }
    if (err != 0) return err;

    int64_t tail_start = n_groups << 3;
    int64_t tail = n_vecs - tail_start;
    if (tail > 0) {
        uint8_t tmp[64] = {0};
        int64_t tail_bytes = (tail * b_tot + 7) >> 3;
        memcpy(tmp, packed_in + n_groups * (int64_t)b_tot, (size_t)tail_bytes);
        uint64_t codes[8];
        unpack_8_codes(tmp, b_tot, codes);
        for (int64_t i = 0; i < tail; ++i) {
            int rc = honey_e8_unrank_one_16d(
                codes[i], k_g, max_r2,
                p2_out + (tail_start + i) * 16,
                g_out + (tail_start + i)
            );
            if (rc != 0) return rc;
        }
    }
    return 0;
}

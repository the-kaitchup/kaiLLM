// SPDX-License-Identifier: Apache-2.0
// Native CUDA kernels for Mistral 5 Sushi-STQ checkpoints (beamivalice/sushi format):
//   - sm64_fwht128_v1 input rotation (SplitMix64 sign flip + 128-pt Sylvester FWHT)
//   - FAST6-G1 (FAST6-V2-G1-EBCH12-C2K): dequant (unrotated & rotated) + fused GEMV
//   - FAST8 (I8-H128-B128H / B64): dequant (unrotated & rotated) + fused GEMV
//   - PAIR1 STQ trellis MoE: fused H_128+suh/svh transforms, multi-rate ragged GEMV
//     (all 21 even rates n=24..64, arbitrary pruned intermediate widths h_e),
//     and chunked active-expert BF16/FP16 prefill dequantization.
//
// Zero external dependencies; pure extern "C" C ABI loadable via kaiLLM's build_cuda_library.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#ifdef _WIN32
#define SUSHI_API __declspec(dllexport)
#else
#define SUSHI_API
#endif

namespace {

constexpr float HAD_SCALE = 0.08838834764831845f;  // 1.0 / sqrt(128.0)

// Verbatim F_128 Gold-trace eBCH(128, 12, 56) quadratic basis masks (beamivalice/sushi).
__device__ __constant__ uint16_t FAST6_G1_EBCH128_Q_U16[32] = {
    0x96AAu, 0x96AAu, 0xA566u, 0xA566u, 0xAA96u, 0x5569u, 0x995Au, 0x66A5u,
    0x5AF0u, 0x69C3u, 0x5500u, 0x99CCu, 0x96C3u, 0xA5F0u, 0x9933u, 0x55FFu,
    0x0CC0u, 0x0C3Fu, 0x6556u, 0x65A9u, 0x596Au, 0x5995u, 0xCF03u, 0xCFFCu,
    0x6060u, 0x3A3Au, 0xF906u, 0xA35Cu, 0x6F6Fu, 0xCACAu, 0x09F6u, 0xAC53u,
};

// Verbatim 2 KiB pre-signed N(0,1)-calibrated FAST6-G1 lookup table (beamivalice/sushi).
__device__ __constant__ __align__(16) int8_t FAST6_G1_BOOK_I8[2048] = {
       1,    1,    3,    4,    5,    7,    8,   10,   12,   13,   15,   17,   18,   20,   22,   24,
      25,   27,   29,   31,   33,   35,   37,   39,   41,   43,   46,   48,   51,   55,   60,   68,
      -1,   -2,   -3,   -5,   -6,   -8,   -9,  -11,  -12,  -14,  -16,  -17,  -19,  -21,  -23,  -24,
     -26,  -28,  -30,  -32,  -34,  -36,  -38,  -40,  -42,  -44,  -47,  -50,  -53,  -58,  -64,  -76,
       1,    2,    3,    5,    6,    8,    9,   11,   12,   14,   16,   17,   19,   21,   23,   24,
      26,   28,   30,   32,   34,   36,   38,   40,   42,   44,   47,   50,   53,   58,   64,   76,
      -1,   -1,   -3,   -4,   -5,   -7,   -8,  -10,  -12,  -13,  -15,  -17,  -18,  -20,  -22,  -24,
     -25,  -27,  -29,  -31,  -33,  -35,  -37,  -39,  -41,  -43,  -46,  -48,  -51,  -55,  -60,  -68,
       1,    2,    3,    5,    6,    8,   10,   12,   14,   16,   18,   20,   22,   24,   26,   28,
      30,   32,   34,   37,   39,   41,   44,   46,   49,   51,   54,   57,   61,   66,   72,   81,
      -1,   -2,   -4,   -5,   -7,   -9,  -11,  -13,  -15,  -17,  -19,  -21,  -23,  -25,  -27,  -29,
     -31,  -33,  -36,  -38,  -40,  -42,  -45,  -47,  -50,  -53,  -56,  -59,  -63,  -68,  -76,  -90,
       1,    2,    4,    5,    7,    9,   11,   13,   15,   17,   19,   21,   23,   25,   27,   29,
      31,   33,   36,   38,   40,   42,   45,   47,   50,   53,   56,   59,   63,   68,   76,   90,
      -1,   -2,   -3,   -5,   -6,   -8,  -10,  -12,  -14,  -16,  -18,  -20,  -22,  -24,  -26,  -28,
     -30,  -32,  -34,  -37,  -39,  -41,  -44,  -46,  -49,  -51,  -54,  -57,  -61,  -66,  -72,  -81,
       1,    2,    4,    6,    8,   10,   12,   14,   16,   19,   21,   23,   26,   28,   31,   33,
      36,   38,   41,   44,   46,   49,   52,   55,   58,   61,   65,   68,   73,   78,   85,   96,
      -1,   -3,   -5,   -7,   -9,  -11,  -13,  -15,  -17,  -20,  -22,  -25,  -27,  -29,  -32,  -35,
     -37,  -40,  -42,  -45,  -48,  -50,  -53,  -56,  -59,  -63,  -66,  -70,  -75,  -81,  -90, -107,
       1,    3,    5,    7,    9,   11,   13,   15,   17,   20,   22,   25,   27,   29,   32,   35,
      37,   40,   42,   45,   48,   50,   53,   56,   59,   63,   66,   70,   75,   81,   90,  107,
      -1,   -2,   -4,   -6,   -8,  -10,  -12,  -14,  -16,  -19,  -21,  -23,  -26,  -28,  -31,  -33,
     -36,  -38,  -41,  -44,  -46,  -49,  -52,  -55,  -58,  -61,  -65,  -68,  -73,  -78,  -85,  -96,
       1,    2,    4,    7,    9,   11,   14,   17,   19,   22,   25,   28,   31,   34,   37,   40,
      43,   46,   49,   52,   55,   58,   62,   65,   69,   73,   77,   81,   87,   93,  101,  115,
      -1,   -3,   -5,   -8,  -10,  -13,  -15,  -18,  -21,  -24,  -26,  -29,  -32,  -35,  -38,  -41,
     -44,  -47,  -50,  -54,  -57,  -60,  -63,  -67,  -71,  -75,  -79,  -84,  -90,  -97, -107, -127,
       1,    3,    5,    8,   10,   13,   15,   18,   21,   24,   26,   29,   32,   35,   38,   41,
      44,   47,   50,   54,   57,   60,   63,   67,   71,   75,   79,   84,   90,   97,  107,  127,
      -1,   -2,   -4,   -7,   -9,  -11,  -14,  -17,  -19,  -22,  -25,  -28,  -31,  -34,  -37,  -40,
     -43,  -46,  -49,  -52,  -55,  -58,  -62,  -65,  -69,  -73,  -77,  -81,  -87,  -93, -101, -115,
       0,    0,    1,    2,    2,    3,    4,    5,    6,    6,    7,    8,    9,   10,   11,   12,
      12,   13,   14,   15,   16,   17,   18,   19,   20,   21,   23,   24,   25,   27,   30,   34,
       0,   -1,   -1,   -2,   -3,   -4,   -4,   -5,   -6,   -7,   -8,   -8,   -9,  -10,  -11,  -12,
     -13,  -14,  -15,  -16,  -17,  -18,  -19,  -20,  -21,  -22,  -23,  -25,  -26,  -29,  -32,  -38,
       0,    1,    1,    2,    3,    4,    4,    5,    6,    7,    8,    8,    9,   10,   11,   12,
      13,   14,   15,   16,   17,   18,   19,   20,   21,   22,   23,   25,   26,   29,   32,   38,
       0,    0,   -1,   -2,   -2,   -3,   -4,   -5,   -6,   -6,   -7,   -8,   -9,  -10,  -11,  -12,
     -12,  -13,  -14,  -15,  -16,  -17,  -18,  -19,  -20,  -21,  -23,  -24,  -25,  -27,  -30,  -34,
       0,    1,    1,    2,    3,    4,    5,    6,    7,    8,    9,   10,   11,   12,   13,   14,
      15,   16,   17,   18,   19,   20,   22,   23,   24,   25,   27,   28,   30,   33,   36,   40,
       0,   -1,   -2,   -2,   -3,   -4,   -5,   -6,   -7,   -8,   -9,  -10,  -11,  -12,  -13,  -14,
     -15,  -16,  -18,  -19,  -20,  -21,  -22,  -23,  -25,  -26,  -28,  -29,  -31,  -34,  -38,  -45,
       0,    1,    2,    2,    3,    4,    5,    6,    7,    8,    9,   10,   11,   12,   13,   14,
      15,   16,   18,   19,   20,   21,   22,   23,   25,   26,   28,   29,   31,   34,   38,   45,
       0,   -1,   -1,   -2,   -3,   -4,   -5,   -6,   -7,   -8,   -9,  -10,  -11,  -12,  -13,  -14,
     -15,  -16,  -17,  -18,  -19,  -20,  -22,  -23,  -24,  -25,  -27,  -28,  -30,  -33,  -36,  -40,
       0,    1,    2,    3,    4,    5,    6,    7,    8,    9,   10,   11,   13,   14,   15,   16,
      18,   19,   20,   22,   23,   24,   26,   27,   29,   30,   32,   34,   36,   39,   42,   48,
       0,   -1,   -2,   -3,   -4,   -5,   -6,   -7,   -8,  -10,  -11,  -12,  -13,  -14,  -16,  -17,
     -18,  -20,  -21,  -22,  -24,  -25,  -26,  -28,  -29,  -31,  -33,  -35,  -37,  -40,  -45,  -53,
       0,    1,    2,    3,    4,    5,    6,    7,    8,   10,   11,   12,   13,   14,   16,   17,
      18,   20,   21,   22,   24,   25,   26,   28,   29,   31,   33,   35,   37,   40,   45,   53,
       0,   -1,   -2,   -3,   -4,   -5,   -6,   -7,   -8,   -9,  -10,  -11,  -13,  -14,  -15,  -16,
     -18,  -19,  -20,  -22,  -23,  -24,  -26,  -27,  -29,  -30,  -32,  -34,  -36,  -39,  -42,  -48,
       0,    1,    2,    3,    4,    5,    7,    8,    9,   11,   12,   14,   15,   17,   18,   20,
      21,   23,   24,   26,   27,   29,   31,   32,   34,   36,   38,   40,   43,   46,   50,   57,
       0,   -1,   -2,   -4,   -5,   -6,   -7,   -9,  -10,  -12,  -13,  -14,  -16,  -17,  -19,  -20,
     -22,  -23,  -25,  -27,  -28,  -30,  -31,  -33,  -35,  -37,  -39,  -42,  -45,  -48,  -53,  -63,
       0,    1,    2,    4,    5,    6,    7,    9,   10,   12,   13,   14,   16,   17,   19,   20,
      22,   23,   25,   27,   28,   30,   31,   33,   35,   37,   39,   42,   45,   48,   53,   63,
       0,   -1,   -2,   -3,   -4,   -5,   -7,   -8,   -9,  -11,  -12,  -14,  -15,  -17,  -18,  -20,
     -21,  -23,  -24,  -26,  -27,  -29,  -31,  -32,  -34,  -36,  -38,  -40,  -43,  -46,  -50,  -57,
       0,    0,    0,    1,    1,    1,    2,    2,    3,    3,    3,    4,    4,    5,    5,    6,
       6,    6,    7,    7,    8,    8,    9,    9,   10,   10,   11,   12,   12,   13,   15,   17,
       0,    0,    0,   -1,   -1,   -2,   -2,   -2,   -3,   -3,   -4,   -4,   -4,   -5,   -5,   -6,
      -6,   -7,   -7,   -8,   -8,   -9,   -9,  -10,  -10,  -11,  -11,  -12,  -13,  -14,  -16,  -19,
       0,    0,    0,    1,    1,    2,    2,    2,    3,    3,    4,    4,    4,    5,    5,    6,
       6,    7,    7,    8,    8,    9,    9,   10,   10,   11,   11,   12,   13,   14,   16,   19,
       0,    0,    0,   -1,   -1,   -1,   -2,   -2,   -3,   -3,   -3,   -4,   -4,   -5,   -5,   -6,
      -6,   -6,   -7,   -7,   -8,   -8,   -9,   -9,  -10,  -10,  -11,  -12,  -12,  -13,  -15,  -17,
       0,    0,    0,    1,    1,    2,    2,    3,    3,    4,    4,    5,    5,    6,    6,    7,
       7,    8,    8,    9,    9,   10,   11,   11,   12,   12,   13,   14,   15,   16,   18,   20,
       0,    0,   -1,   -1,   -1,   -2,   -2,   -3,   -3,   -4,   -4,   -5,   -5,   -6,   -6,   -7,
      -7,   -8,   -9,   -9,  -10,  -10,  -11,  -11,  -12,  -13,  -14,  -14,  -15,  -17,  -19,  -22,
       0,    0,    1,    1,    1,    2,    2,    3,    3,    4,    4,    5,    5,    6,    6,    7,
       7,    8,    9,    9,   10,   10,   11,   11,   12,   13,   14,   14,   15,   17,   19,   22,
       0,    0,    0,   -1,   -1,   -2,   -2,   -3,   -3,   -4,   -4,   -5,   -5,   -6,   -6,   -7,
      -7,   -8,   -8,   -9,   -9,  -10,  -11,  -11,  -12,  -12,  -13,  -14,  -15,  -16,  -18,  -20,
       0,    0,    1,    1,    2,    2,    3,    3,    4,    4,    5,    5,    6,    7,    7,    8,
       9,    9,   10,   11,   11,   12,   13,   13,   14,   15,   16,   17,   18,   19,   21,   24,
       0,    0,   -1,   -1,   -2,   -2,   -3,   -3,   -4,   -5,   -5,   -6,   -6,   -7,   -8,   -8,
      -9,  -10,  -10,  -11,  -12,  -12,  -13,  -14,  -14,  -15,  -16,  -17,  -18,  -20,  -22,  -26,
       0,    0,    1,    1,    2,    2,    3,    3,    4,    5,    5,    6,    6,    7,    8,    8,
       9,   10,   10,   11,   12,   12,   13,   14,   14,   15,   16,   17,   18,   20,   22,   26,
       0,    0,   -1,   -1,   -2,   -2,   -3,   -3,   -4,   -4,   -5,   -5,   -6,   -7,   -7,   -8,
      -9,   -9,  -10,  -11,  -11,  -12,  -13,  -13,  -14,  -15,  -16,  -17,  -18,  -19,  -21,  -24,
       0,    0,    1,    1,    2,    2,    3,    4,    4,    5,    6,    7,    7,    8,    9,   10,
      10,   11,   12,   13,   13,   14,   15,   16,   17,   18,   19,   20,   21,   23,   25,   28,
       0,    0,   -1,   -2,   -2,   -3,   -3,   -4,   -5,   -6,   -6,   -7,   -8,   -8,   -9,  -10,
     -11,  -11,  -12,  -13,  -14,  -15,  -15,  -16,  -17,  -18,  -19,  -21,  -22,  -24,  -26,  -31,
       0,    0,    1,    2,    2,    3,    3,    4,    5,    6,    6,    7,    8,    8,    9,   10,
      11,   11,   12,   13,   14,   15,   15,   16,   17,   18,   19,   21,   22,   24,   26,   31,
       0,    0,   -1,   -1,   -2,   -2,   -3,   -4,   -4,   -5,   -6,   -7,   -7,   -8,   -9,  -10,
     -10,  -11,  -12,  -13,  -13,  -14,  -15,  -16,  -17,  -18,  -19,  -20,  -21,  -23,  -25,  -28,
       0,    0,    0,    0,    0,    0,    1,    1,    1,    1,    1,    2,    2,    2,    2,    3,
       3,    3,    3,    3,    4,    4,    4,    4,    5,    5,    5,    6,    6,    6,    7,    8,
       0,    0,    0,    0,    0,   -1,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -2,   -2,   -3,
      -3,   -3,   -3,   -4,   -4,   -4,   -4,   -5,   -5,   -5,   -5,   -6,   -6,   -7,   -8,   -9,
       0,    0,    0,    0,    0,    1,    1,    1,    1,    1,    2,    2,    2,    2,    2,    3,
       3,    3,    3,    4,    4,    4,    4,    5,    5,    5,    5,    6,    6,    7,    8,    9,
       0,    0,    0,    0,    0,    0,   -1,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -2,   -3,
      -3,   -3,   -3,   -3,   -4,   -4,   -4,   -4,   -5,   -5,   -5,   -6,   -6,   -6,   -7,   -8,
       0,    0,    0,    0,    0,    1,    1,    1,    1,    2,    2,    2,    2,    3,    3,    3,
       3,    4,    4,    4,    4,    5,    5,    5,    6,    6,    6,    7,    7,    8,    9,   10,
       0,    0,    0,    0,    0,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -2,   -3,   -3,   -3,
      -3,   -4,   -4,   -4,   -5,   -5,   -5,   -5,   -6,   -6,   -7,   -7,   -7,   -8,   -9,  -11,
       0,    0,    0,    0,    0,    1,    1,    1,    1,    2,    2,    2,    2,    3,    3,    3,
       3,    4,    4,    4,    5,    5,    5,    5,    6,    6,    7,    7,    7,    8,    9,   11,
       0,    0,    0,    0,    0,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -2,   -3,   -3,   -3,
      -3,   -4,   -4,   -4,   -4,   -5,   -5,   -5,   -6,   -6,   -6,   -7,   -7,   -8,   -9,  -10,
       0,    0,    0,    0,    1,    1,    1,    1,    2,    2,    2,    2,    3,    3,    3,    4,
       4,    4,    5,    5,    5,    6,    6,    6,    7,    7,    8,    8,    9,    9,   10,   12,
       0,    0,    0,    0,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -3,   -3,   -3,   -4,   -4,
      -4,   -5,   -5,   -5,   -6,   -6,   -6,   -7,   -7,   -7,   -8,   -8,   -9,  -10,  -11,  -13,
       0,    0,    0,    0,    1,    1,    1,    1,    2,    2,    2,    3,    3,    3,    4,    4,
       4,    5,    5,    5,    6,    6,    6,    7,    7,    7,    8,    8,    9,   10,   11,   13,
       0,    0,    0,    0,   -1,   -1,   -1,   -1,   -2,   -2,   -2,   -2,   -3,   -3,   -3,   -4,
      -4,   -4,   -5,   -5,   -5,   -6,   -6,   -6,   -7,   -7,   -8,   -8,   -9,   -9,  -10,  -12,
       0,    0,    0,    0,    1,    1,    1,    2,    2,    2,    3,    3,    3,    4,    4,    5,
       5,    5,    6,    6,    6,    7,    7,    8,    8,    9,    9,   10,   10,   11,   12,   14,
       0,    0,    0,   -1,   -1,   -1,   -1,   -2,   -2,   -3,   -3,   -3,   -4,   -4,   -4,   -5,
      -5,   -5,   -6,   -6,   -7,   -7,   -7,   -8,   -8,   -9,   -9,  -10,  -11,  -12,  -13,  -15,
       0,    0,    0,    1,    1,    1,    1,    2,    2,    3,    3,    3,    4,    4,    4,    5,
       5,    5,    6,    6,    7,    7,    7,    8,    8,    9,    9,   10,   11,   12,   13,   15,
       0,    0,    0,    0,   -1,   -1,   -1,   -2,   -2,   -2,   -3,   -3,   -3,   -4,   -4,   -5,
      -5,   -5,   -6,   -6,   -6,   -7,   -7,   -8,   -8,   -9,   -9,  -10,  -10,  -11,  -12,  -14,
};

struct Pair1Row {
    uint32_t mult;
    uint32_t rot;
    uint32_t mask0;
    uint32_t mask1;
};

// Verbatim pair1-w16-v1 constants for even rates n = 24, 26, ..., 64 (beamivalice/sushi).
__device__ __constant__ Pair1Row PAIR1_TABLE[21] = {
    {0x58F41BF3u,  3u, 0x8ED78C13u, 0x8EEE8C03u},  // n24
    {0x58F41BF3u,  3u, 0x8ED78C13u, 0x8EEE8C03u},  // n26
    {0x7AA2BE15u,  3u, 0x8ED78C13u, 0x8ECE8C03u},  // n28
    {0x7B229E11u,  3u, 0x8ED78C13u, 0x8ECE8C03u},  // n30
    {0x3B22BE15u,  3u, 0x8ED78C13u, 0x8ECE8C03u},  // n32
    {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu},  // n34
    {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu},  // n36
    {0x46C63E17u, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n38
    {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu},  // n40
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n42
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n44
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n46
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n48
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n50
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n52
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},  // n54
    {0x82439F67u, 19u, 0x8E6E8F9Au, 0x8E258FAEu},  // n56
    {0xE2C7FC0Du, 19u, 0x8F408FB0u, 0x8F918F89u},  // n58
    {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u},  // n60
    {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u},  // n62
    {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u},  // n64
};

// ---- Shared Math Helpers -----------------------------------------------------------------------

__device__ __forceinline__ float sm64_sign_f32(uint32_t k) {
    uint64_t z = static_cast<uint64_t>(k) + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float4 fwht128_warp(float4 v, int lane) {
    const float a = v.x + v.y;
    const float b = v.x - v.y;
    const float c = v.z + v.w;
    const float d = v.z - v.w;
    v = make_float4(a + c, b + d, a - c, b - d);
#pragma unroll
    for (int bit = 1; bit <= 16; bit <<= 1) {
        float4 p;
        p.x = __shfl_xor_sync(0xffffffffu, v.x, bit);
        p.y = __shfl_xor_sync(0xffffffffu, v.y, bit);
        p.z = __shfl_xor_sync(0xffffffffu, v.z, bit);
        p.w = __shfl_xor_sync(0xffffffffu, v.w, bit);
        if (lane & bit) {
            v.x = p.x - v.x;
            v.y = p.y - v.y;
            v.z = p.z - v.z;
            v.w = p.w - v.w;
        } else {
            v.x = v.x + p.x;
            v.y = v.y + p.y;
            v.z = v.z + p.z;
            v.w = v.w + p.w;
        }
    }
    v.x *= HAD_SCALE;
    v.y *= HAD_SCALE;
    v.z *= HAD_SCALE;
    v.w *= HAD_SCALE;
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float4 load_bf16x4(const __nv_bfloat16* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(h[0]);
    const float2 f1 = __bfloat1622float2(h[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, float4 v) {
    __nv_bfloat162 h[2];
    h[0] = __floats2bfloat162_rn(v.x, v.y);
    h[1] = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(p) = *reinterpret_cast<const uint2*>(h);
}

__device__ __forceinline__ float4 load_f16x4(const __half* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    const float2 f0 = __half22float2(h[0]);
    const float2 f1 = __half22float2(h[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 load_f32x4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

__device__ __forceinline__ void store_f32x4(float* p, float4 v) {
    *reinterpret_cast<float4*>(p) = v;
}

// ---- sm64_fwht128_v1 Rotation Kernels ----------------------------------------------------------

template <typename T>
__global__ void sm64_fwht128_kernel(const T* __restrict__ x, T* __restrict__ y,
                                    int M, int K, int col_offset) {
    const int row = blockIdx.y;
    const int g = blockIdx.x;
    const int lane = threadIdx.x;
    if (row >= M) return;
    const int col = g * 128 + lane * 4;
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(col);
    float4 v;
    if constexpr (sizeof(T) == 2) {
        v = load_bf16x4(x + off);
    } else {
        v = load_f32x4(x + off);
    }
    const uint32_t k0 = static_cast<uint32_t>(col_offset + col);
    v.x *= sm64_sign_f32(k0 + 0u);
    v.y *= sm64_sign_f32(k0 + 1u);
    v.z *= sm64_sign_f32(k0 + 2u);
    v.w *= sm64_sign_f32(k0 + 3u);
    v = fwht128_warp(v, lane);
    if constexpr (sizeof(T) == 2) {
        store_bf16x4(y + off, v);
    } else {
        store_f32x4(y + off, v);
    }
}

// ---- FAST6-G1 (FAST6-V2-G1-EBCH12-C2K) Helpers & Kernels ---------------------------------------

__device__ __forceinline__ uint32_t fast6_g1_ebch12_sub16_mask(uint32_t code12, uint32_t sub16) {
    const uint32_t f7 = code12 & 127u;
    const uint32_t inv = (code12 >> 7) & 1u;
    const uint32_t inv_eff = inv ^ (static_cast<uint32_t>(__popc((f7 >> 4) & sub16)) & 1u);
    uint32_t m = (0u - inv_eff) & 0xFFFFu;
    m ^= (0u - ((f7 >> 0) & 1u)) & 0xAAAAu;
    m ^= (0u - ((f7 >> 1) & 1u)) & 0xCCCCu;
    m ^= (0u - ((f7 >> 2) & 1u)) & 0xF0F0u;
    m ^= (0u - ((f7 >> 3) & 1u)) & 0xFF00u;
    const uint32_t c = code12 >> 8;
    m ^= (0u - ((c >> 0) & 1u)) & static_cast<uint32_t>(FAST6_G1_EBCH128_Q_U16[sub16]);
    m ^= (0u - ((c >> 1) & 1u)) & static_cast<uint32_t>(FAST6_G1_EBCH128_Q_U16[8u + sub16]);
    m ^= (0u - ((c >> 2) & 1u)) & static_cast<uint32_t>(FAST6_G1_EBCH128_Q_U16[16u + sub16]);
    m ^= (0u - ((c >> 3) & 1u)) & static_cast<uint32_t>(FAST6_G1_EBCH128_Q_U16[24u + sub16]);
    return m;
}

__device__ __forceinline__ float4 fast6_g1_decode4_f32(const int8_t* book_row, uint32_t q16,
                                                       uint32_t l8, uint32_t pm4) {
    const uint32_t i0 = ((pm4 & 1u) << 6) | ((l8 & 3u) << 4) | (q16 & 15u);
    const uint32_t i1 = ((pm4 & 2u) << 5) | ((l8 & 12u) << 2) | ((q16 >> 4) & 15u);
    const uint32_t i2 = ((pm4 & 4u) << 4) | (l8 & 48u) | ((q16 >> 8) & 15u);
    const uint32_t i3 = ((pm4 & 8u) << 3) | ((l8 & 192u) >> 2) | ((q16 >> 12) & 15u);
    return make_float4(static_cast<float>(book_row[i0]), static_cast<float>(book_row[i1]),
                       static_cast<float>(book_row[i2]), static_cast<float>(book_row[i3]));
}

// Full FAST6-G1 dequantization into unrotated BF16 [N, K]: H_128(q_i8 * scales[n]) * sm64_sign.
// Grid: (G = K/128, N), Block: 32 threads (1 warp per 128-element block).
__global__ void fast6_g1_dequant_bf16_kernel(const uint32_t* __restrict__ w,
                                             const float* __restrict__ scales,
                                             __nv_bfloat16* __restrict__ out,
                                             int N, int K_words, int K, int col_offset) {
    const int n = blockIdx.y;
    const int g = blockIdx.x;
    const int lane = threadIdx.x;
    if (n >= N) return;
    const int G = K >> 7;
    const uint32_t* w_row = w + static_cast<size_t>(n) * static_cast<size_t>(K_words);
    const uint16_t* meta_ptr = reinterpret_cast<const uint16_t*>(w_row + static_cast<size_t>(G) * 24u);
    const uint32_t meta_u16 = static_cast<uint32_t>(meta_ptr[g]);
    const uint32_t* blk = w_row + static_cast<size_t>(g) * 24u;
    const uint32_t sub16 = static_cast<uint32_t>(lane >> 2);
    const uint32_t q_in_16 = static_cast<uint32_t>(lane & 3);
    const uint32_t q_in_g = static_cast<uint32_t>(lane);
    const uint32_t q16 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(blk)[q_in_g]);
    const uint32_t l8 = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(blk + 16u)[q_in_g]);
    const uint32_t mask16 = fast6_g1_ebch12_sub16_mask(meta_u16 >> 4, sub16);
    const int8_t* book_row = FAST6_G1_BOOK_I8 + ((meta_u16 & 15u) << 7);
    float4 v = fast6_g1_decode4_f32(book_row, q16, l8, (mask16 >> (q_in_16 * 4u)) & 15u);
    const float sc = scales[n];
    v.x *= sc;
    v.y *= sc;
    v.z *= sc;
    v.w *= sc;
    v = fwht128_warp(v, lane);
    const int col = g * 128 + lane * 4;
    const uint32_t k0 = static_cast<uint32_t>(col_offset + col);
    v.x *= sm64_sign_f32(k0 + 0u);
    v.y *= sm64_sign_f32(k0 + 1u);
    v.z *= sm64_sign_f32(k0 + 2u);
    v.w *= sm64_sign_f32(k0 + 3u);
    store_bf16x4(out + static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(col), v);
}

// Rotated-space exact FAST6-G1 decode (integer book values in [-127, 127], exact in BF16) [N, K].
// Used for large-M cuBLAS GEMM: y = (x_rot @ W_q_rot.T) * scales.
// Grid: (G = K/128, (N + 3) / 4), Block: 128 threads (4 warps).
__global__ void fast6_g1_dequant_rot_bf16_kernel(const uint32_t* __restrict__ w,
                                                 __nv_bfloat16* __restrict__ out,
                                                 int N, int K_words, int K) {
    __shared__ __align__(16) int8_t s_book[2048];
    const int tid = threadIdx.x;
    reinterpret_cast<uint4*>(s_book)[tid] = reinterpret_cast<const uint4*>(FAST6_G1_BOOK_I8)[tid];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.y * 4 + warp;
    const int g = blockIdx.x;
    if (n >= N) return;

    const int G = K >> 7;
    const uint32_t* w_row = w + static_cast<size_t>(n) * static_cast<size_t>(K_words);
    const uint16_t* meta_ptr = reinterpret_cast<const uint16_t*>(w_row + static_cast<size_t>(G) * 24u);
    const uint32_t meta_u16 = static_cast<uint32_t>(meta_ptr[g]);
    const uint32_t* blk = w_row + static_cast<size_t>(g) * 24u;
    const uint32_t sub16 = static_cast<uint32_t>(lane >> 2);
    const uint32_t q_in_16 = static_cast<uint32_t>(lane & 3);
    const uint32_t q16 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(blk)[lane]);
    const uint32_t l8 = static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(blk + 16u)[lane]);
    const uint32_t mask16 = fast6_g1_ebch12_sub16_mask(meta_u16 >> 4, sub16);
    const int8_t* book_row = s_book + ((meta_u16 & 15u) << 7);
    const float4 v = fast6_g1_decode4_f32(book_row, q16, l8, (mask16 >> (q_in_16 * 4u)) & 15u);
    const int col = g * 128 + lane * 4;
    store_bf16x4(out + static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(col), v);
}

// Fused FAST6-G1 GEMV on pre-rotated activations x_rot [M, K] -> y [M, N].
// Block: 128 threads (4 warps = 4 output rows), grid.x = (N + 3) / 4, grid.y = (M + 3) / 4.
template <typename ActT, typename OutT>
__global__ void fast6_g1_gemv_kernel(const ActT* __restrict__ x_rot,
                                     const uint32_t* __restrict__ w,
                                     const float* __restrict__ scales,
                                     OutT* __restrict__ y,
                                     int M, int N, int K_words, int K) {
    __shared__ __align__(16) int8_t s_book[2048];
    const int tid = threadIdx.x;
    reinterpret_cast<uint4*>(s_book)[tid] = reinterpret_cast<const uint4*>(FAST6_G1_BOOK_I8)[tid];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 4;
    if (n >= N || m0 >= M) return;
    const int bm = min(4, M - m0);

    const int G = K >> 7;
    const uint32_t* w_row = w + static_cast<size_t>(n) * static_cast<size_t>(K_words);
    const uint16_t* meta_ptr = reinterpret_cast<const uint16_t*>(w_row + static_cast<size_t>(G) * 24u);
    const uint32_t sub16 = static_cast<uint32_t>(lane & 7);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = lane >> 3; g < G; g += 4) {
        const uint32_t meta_u16 = static_cast<uint32_t>(meta_ptr[g]);
        const int8_t* book_row = s_book + ((meta_u16 & 15u) << 7);
        const uint32_t mask16 = fast6_g1_ebch12_sub16_mask(meta_u16 >> 4, sub16);
        const uint32_t* blk = w_row + static_cast<size_t>(g) * 24u;
        const uint32_t h0 = blk[sub16 * 2u];
        const uint32_t h1 = blk[sub16 * 2u + 1u];
        const uint32_t l4 = blk[16u + sub16];

        const float4 w0 = fast6_g1_decode4_f32(book_row, h0 & 0xFFFFu, l4 & 0xFFu, mask16 & 15u);
        const float4 w1 = fast6_g1_decode4_f32(book_row, h0 >> 16, (l4 >> 8) & 0xFFu, (mask16 >> 4) & 15u);
        const float4 w2 = fast6_g1_decode4_f32(book_row, h1 & 0xFFFFu, (l4 >> 16) & 0xFFu, (mask16 >> 8) & 15u);
        const float4 w3 = fast6_g1_decode4_f32(book_row, h1 >> 16, (l4 >> 24) & 0xFFu, (mask16 >> 12) & 15u);

        const int col = g * 128 + static_cast<int>(sub16) * 16;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < bm) {
                const ActT* xp = x_rot + static_cast<size_t>(m0 + r) * static_cast<size_t>(K) + static_cast<size_t>(col);
                float4 x0, x1, x2, x3;
                if constexpr (sizeof(ActT) == 2) {
                    x0 = load_bf16x4(xp + 0);
                    x1 = load_bf16x4(xp + 4);
                    x2 = load_bf16x4(xp + 8);
                    x3 = load_bf16x4(xp + 12);
                } else {
                    x0 = load_f32x4(xp + 0);
                    x1 = load_f32x4(xp + 4);
                    x2 = load_f32x4(xp + 8);
                    x3 = load_f32x4(xp + 12);
                }
                const float d0 = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x0.z, w0.z, x0.w * w0.w)));
                const float d1 = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, fmaf(x1.z, w1.z, x1.w * w1.w)));
                const float d2 = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x2.z, w2.z, x2.w * w2.w)));
                const float d3 = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, fmaf(x3.z, w3.z, x3.w * w3.w)));
                acc[r] += (d0 + d1) + (d2 + d3);
            }
        }
    }

    const float sc = scales[n];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < bm) {
            const float sum = warp_sum(acc[r]) * sc;
            if (lane == 0) {
                const size_t out_idx = static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n);
                if constexpr (sizeof(OutT) == 2) {
                    y[out_idx] = __float2bfloat16_rn(sum);
                } else {
                    y[out_idx] = sum;
                }
            }
        }
    }
}

// ---- FAST8 (I8-H128-B128H / B64) Kernels -------------------------------------------------------

// Full FAST8 dequantization into unrotated BF16 [N, K].
// Grid: (K / 128, N), Block: 32 threads.
__global__ void fast8_dequant_bf16_kernel(const int8_t* __restrict__ w,
                                          const __half* __restrict__ scales,
                                          __nv_bfloat16* __restrict__ out,
                                          int N, int K, int g_shift, int col_offset) {
    const int n = blockIdx.y;
    const int g128 = blockIdx.x;
    const int lane = threadIdx.x;
    if (n >= N) return;
    const int col = g128 * 128 + lane * 4;
    const size_t off = static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(col);
    const char4 q = *reinterpret_cast<const char4*>(w + off);
    const float sc = __half2float(scales[static_cast<size_t>(col >> g_shift) * static_cast<size_t>(N) + static_cast<size_t>(n)]);
    float4 v = make_float4(static_cast<float>(q.x) * sc, static_cast<float>(q.y) * sc,
                           static_cast<float>(q.z) * sc, static_cast<float>(q.w) * sc);
    v = fwht128_warp(v, lane);
    const uint32_t k0 = static_cast<uint32_t>(col_offset + col);
    v.x *= sm64_sign_f32(k0 + 0u);
    v.y *= sm64_sign_f32(k0 + 1u);
    v.z *= sm64_sign_f32(k0 + 2u);
    v.w *= sm64_sign_f32(k0 + 3u);
    store_bf16x4(out + off, v);
}

// Rotated-space FAST8 dequantization (q_i8 * scale) into BF16 [N, K] for cuBLAS GEMM.
// Grid: (K / 128, (N + 3) / 4), Block: 128 threads.
__global__ void fast8_dequant_rot_bf16_kernel(const int8_t* __restrict__ w,
                                              const __half* __restrict__ scales,
                                              __nv_bfloat16* __restrict__ out,
                                              int N, int K, int g_shift) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.y * 4 + warp;
    const int g128 = blockIdx.x;
    if (n >= N) return;
    const int col = g128 * 128 + lane * 4;
    const size_t off = static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(col);
    const char4 q = *reinterpret_cast<const char4*>(w + off);
    const float sc = __half2float(scales[static_cast<size_t>(col >> g_shift) * static_cast<size_t>(N) + static_cast<size_t>(n)]);
    const float4 v = make_float4(static_cast<float>(q.x) * sc, static_cast<float>(q.y) * sc,
                                 static_cast<float>(q.z) * sc, static_cast<float>(q.w) * sc);
    store_bf16x4(out + off, v);
}

// Fused FAST8 GEMV on pre-rotated activations x_rot [M, K] -> y [M, N].
template <typename ActT, typename OutT>
__global__ void fast8_gemv_kernel(const ActT* __restrict__ x_rot,
                                  const int8_t* __restrict__ w,
                                  const __half* __restrict__ scales,
                                  OutT* __restrict__ y,
                                  int M, int N, int K, int g_shift) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 4;
    if (n >= N || m0 >= M) return;
    const int bm = min(4, M - m0);
    const int8_t* w_row = w + static_cast<size_t>(n) * static_cast<size_t>(K);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int col = lane * 16; col < K; col += 512) {
        const float sc = __half2float(scales[static_cast<size_t>(col >> g_shift) * static_cast<size_t>(N) + static_cast<size_t>(n)]);
        const uint4 raw = *reinterpret_cast<const uint4*>(w_row + col);
        const char4 c0 = *reinterpret_cast<const char4*>(&raw.x);
        const char4 c1 = *reinterpret_cast<const char4*>(&raw.y);
        const char4 c2 = *reinterpret_cast<const char4*>(&raw.z);
        const char4 c3 = *reinterpret_cast<const char4*>(&raw.w);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < bm) {
                const ActT* xp = x_rot + static_cast<size_t>(m0 + r) * static_cast<size_t>(K) + static_cast<size_t>(col);
                float4 x0, x1, x2, x3;
                if constexpr (sizeof(ActT) == 2) {
                    x0 = load_bf16x4(xp + 0);
                    x1 = load_bf16x4(xp + 4);
                    x2 = load_bf16x4(xp + 8);
                    x3 = load_bf16x4(xp + 12);
                } else {
                    x0 = load_f32x4(xp + 0);
                    x1 = load_f32x4(xp + 4);
                    x2 = load_f32x4(xp + 8);
                    x3 = load_f32x4(xp + 12);
                }
                const float d0 = fmaf(x0.x, float(c0.x), fmaf(x0.y, float(c0.y), fmaf(x0.z, float(c0.z), x0.w * float(c0.w))));
                const float d1 = fmaf(x1.x, float(c1.x), fmaf(x1.y, float(c1.y), fmaf(x1.z, float(c1.z), x1.w * float(c1.w))));
                const float d2 = fmaf(x2.x, float(c2.x), fmaf(x2.y, float(c2.y), fmaf(x2.z, float(c2.z), x2.w * float(c2.w))));
                const float d3 = fmaf(x3.x, float(c3.x), fmaf(x3.y, float(c3.y), fmaf(x3.z, float(c3.z), x3.w * float(c3.w))));
                acc[r] = fmaf((d0 + d1) + (d2 + d3), sc, acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < bm) {
            const float sum = warp_sum(acc[r]);
            if (lane == 0) {
                const size_t out_idx = static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n);
                if constexpr (sizeof(OutT) == 2) {
                    y[out_idx] = __float2bfloat16_rn(sum);
                } else {
                    y[out_idx] = sum;
                }
            }
        }
    }
}

// ---- PAIR1 STQ Trellis MoE Helpers & Kernels ---------------------------------------------------

__device__ __forceinline__ uint32_t pair1_window(const uint32_t* tile_u32, uint32_t W, uint32_t n, uint32_t j) {
    const uint32_t end = ((j + 1u) * n) >> 3;
    const uint32_t last = (end - 1u) >> 5;
    const uint32_t prev = (last == 0u) ? (W - 1u) : (last - 1u);
    const uint32_t shift = (0u - end) & 31u;
    const uint32_t lo = tile_u32[last];
    const uint32_t hi = tile_u32[prev];
    return __funnelshift_r(lo, hi, shift) & 0xFFFFu;
}

// Decodes PAIR1 weight pair (w0, w1) WITHOUT the exact 4096.0f (2^12) factor.
__device__ __forceinline__ float2 pair1_decode_pair_unscaled(uint32_t cw16, const Pair1Row& p) {
    const uint32_t prod = cw16 * p.mult;
    const uint32_t q = __funnelshift_l(prod, prod, p.rot);
    const uint32_t h0_u = prod & p.mask0;
    const uint32_t h1_u = q & p.mask1;
    const __half2 h0 = *reinterpret_cast<const __half2*>(&h0_u);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&h1_u);
    return make_float2(__half2float(__hadd(__low2half(h0), __high2half(h0))),
                       __half2float(__hadd(__low2half(h1), __high2half(h1))));
}

// Input transform: x_rot[r, 0:K_e] = H_128(x[r / act_div, 0:K_e] * suh[e, 0:K_e]), zero-padded to max_K.
// Grid: (max_K / 128, R), Block: 32 threads.
template <typename ActT>
__global__ void pair1_moe_had_in_kernel(const ActT* __restrict__ x,
                                        const int32_t* __restrict__ ids,
                                        const __half* __restrict__ suh_flat,
                                        const int64_t* __restrict__ suh_offs,
                                        const int32_t* __restrict__ expert_in_dim,
                                        float* __restrict__ x_rot,
                                        int R, int act_div, int max_K, int E) {
    const int r = blockIdx.y;
    const int g = blockIdx.x;
    const int lane = threadIdx.x;
    if (r >= R) return;
    const int col = g * 128 + lane * 4;
    float* dst = x_rot + static_cast<size_t>(r) * static_cast<size_t>(max_K) + static_cast<size_t>(col);
    const int e = ids[r];
    if (e < 0 || e >= E || col >= expert_in_dim[e]) {
        store_f32x4(dst, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        return;
    }
    const int src_row = r / act_div;
    const ActT* src = x + static_cast<size_t>(src_row) * static_cast<size_t>(max_K) + static_cast<size_t>(col);
    float4 xv;
    if constexpr (sizeof(ActT) == 2) {
        xv = load_bf16x4(src);
    } else {
        xv = load_f32x4(src);
    }
    const float4 su = load_f16x4(suh_flat + suh_offs[e] + col);
    xv.x *= su.x;
    xv.y *= su.y;
    xv.z *= su.z;
    xv.w *= su.w;
    store_f32x4(dst, fwht128_warp(xv, lane));
}

// Output transform: y_out[r, 0:N_e] = H_128(y_rot[r, 0:N_e]) * svh[e, 0:N_e], zero-padded to max_N.
// Grid: (max_N / 128, R), Block: 32 threads.
__global__ void pair1_moe_had_out_f32_kernel(const float* __restrict__ y_rot,
                                             const int32_t* __restrict__ ids,
                                             const __half* __restrict__ svh_flat,
                                             const int64_t* __restrict__ svh_offs,
                                             const int32_t* __restrict__ expert_out_dim,
                                             float* __restrict__ y_out,
                                             int R, int max_N, int E) {
    const int r = blockIdx.y;
    const int g = blockIdx.x;
    const int lane = threadIdx.x;
    if (r >= R) return;
    const int col = g * 128 + lane * 4;
    float* dst = y_out + static_cast<size_t>(r) * static_cast<size_t>(max_N) + static_cast<size_t>(col);
    const int e = ids[r];
    if (e < 0 || e >= E || col >= expert_out_dim[e]) {
        store_f32x4(dst, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        return;
    }
    const float4 yv = load_f32x4(y_rot + static_cast<size_t>(r) * static_cast<size_t>(max_N) + static_cast<size_t>(col));
    float4 h = fwht128_warp(yv, lane);
    const float4 sv = load_f16x4(svh_flat + svh_offs[e] + col);
    h.x *= sv.x;
    h.y *= sv.y;
    h.z *= sv.z;
    h.w *= sv.w;
    store_f32x4(dst, h);
}

// Multi-rate ragged PAIR1 GEMV core: y_rot[r, 0:N_e] = x_rot[r, 0:K_e] @ Q_e.T.
// Grid: (max_N / 32, R), Block: 128 threads (4 warps split across IT = K_e / 16).
__global__ void pair1_moe_gemv_core_kernel(const float* __restrict__ x_rot,
                                           const uint32_t* __restrict__ trellis_u32,
                                           const int32_t* __restrict__ ids,
                                           const int64_t* __restrict__ trellis_u32_offs,
                                           const int32_t* __restrict__ expert_in_dim,
                                           const int32_t* __restrict__ expert_out_dim,
                                           const int32_t* __restrict__ expert_rate_n,
                                           float* __restrict__ y_rot,
                                           int R, int max_K, int max_N, int E) {
    constexpr int WARPS = 4;
    __shared__ float smem[WARPS][32];

    const int r = blockIdx.y;
    const int o_pair = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= R) return;

    float* y_out_ptr = y_rot + static_cast<size_t>(r) * static_cast<size_t>(max_N) + static_cast<size_t>(o_pair) * 32u;
    const int e = ids[r];
    if (e < 0 || e >= E || expert_in_dim[e] <= 0 || o_pair * 32 >= expert_out_dim[e]) {
        if (warp == 0) {
            y_out_ptr[lane] = 0.0f;
        }
        return;
    }

    const int K_e = expert_in_dim[e];
    const int IT = K_e >> 4;
    const uint32_t n = static_cast<uint32_t>(expert_rate_n[e]);
    const uint32_t W = n >> 1;
    const Pair1Row p = PAIR1_TABLE[(n - 24u) >> 1];

    const uint32_t* base = trellis_u32 + trellis_u32_offs[e] +
                           static_cast<size_t>(o_pair) * static_cast<size_t>(IT) * static_cast<size_t>(2u * W);
    const float* x_row = x_rot + static_cast<size_t>(r) * static_cast<size_t>(max_K);

    // Matches tensorCorePerm: lane t in 0..31 owns col0 = t/4, col1 = t/4 + 8, rows (t%4)*2+{0,1,8,9}.
    const int row0 = (lane & 3) * 2;
    const int row2 = row0 + 8;
    const uint32_t j_base = static_cast<uint32_t>(lane) * 4u;

    float acc00 = 0.0f, acc01 = 0.0f;  // sub 0: col0, col1
    float acc10 = 0.0f, acc11 = 0.0f;  // sub 1: col0, col1

    for (int k_tile = warp; k_tile < IT; k_tile += WARPS) {
        const float2 x01 = *reinterpret_cast<const float2*>(x_row + k_tile * 16 + row0);
        const float2 x23 = *reinterpret_cast<const float2*>(x_row + k_tile * 16 + row2);
        const uint32_t* t0 = base + static_cast<size_t>(k_tile) * static_cast<size_t>(2u * W);
        const uint32_t* t1 = t0 + W;

        // sub 0 (o_tile = 2 * o_pair)
        {
            const float2 w0 = pair1_decode_pair_unscaled(pair1_window(t0, W, n, j_base + 0u), p);
            const float2 w1 = pair1_decode_pair_unscaled(pair1_window(t0, W, n, j_base + 1u), p);
            const float2 w2 = pair1_decode_pair_unscaled(pair1_window(t0, W, n, j_base + 2u), p);
            const float2 w3 = pair1_decode_pair_unscaled(pair1_window(t0, W, n, j_base + 3u), p);
            acc00 = fmaf(x01.x, w0.x, fmaf(x01.y, w0.y, fmaf(x23.x, w1.x, fmaf(x23.y, w1.y, acc00))));
            acc01 = fmaf(x01.x, w2.x, fmaf(x01.y, w2.y, fmaf(x23.x, w3.x, fmaf(x23.y, w3.y, acc01))));
        }
        // sub 1 (o_tile = 2 * o_pair + 1)
        {
            const float2 w0 = pair1_decode_pair_unscaled(pair1_window(t1, W, n, j_base + 0u), p);
            const float2 w1 = pair1_decode_pair_unscaled(pair1_window(t1, W, n, j_base + 1u), p);
            const float2 w2 = pair1_decode_pair_unscaled(pair1_window(t1, W, n, j_base + 2u), p);
            const float2 w3 = pair1_decode_pair_unscaled(pair1_window(t1, W, n, j_base + 3u), p);
            acc10 = fmaf(x01.x, w0.x, fmaf(x01.y, w0.y, fmaf(x23.x, w1.x, fmaf(x23.y, w1.y, acc10))));
            acc11 = fmaf(x01.x, w2.x, fmaf(x01.y, w2.y, fmaf(x23.x, w3.x, fmaf(x23.y, w3.y, acc11))));
        }
    }

    // Reduce across the 4 lanes sharing the same (col0, col1) inside each warp.
    acc00 += __shfl_xor_sync(0xffffffffu, acc00, 1);
    acc00 += __shfl_xor_sync(0xffffffffu, acc00, 2);
    acc01 += __shfl_xor_sync(0xffffffffu, acc01, 1);
    acc01 += __shfl_xor_sync(0xffffffffu, acc01, 2);
    acc10 += __shfl_xor_sync(0xffffffffu, acc10, 1);
    acc10 += __shfl_xor_sync(0xffffffffu, acc10, 2);
    acc11 += __shfl_xor_sync(0xffffffffu, acc11, 1);
    acc11 += __shfl_xor_sync(0xffffffffu, acc11, 2);

    if ((lane & 3) == 0) {
        const int col0 = lane >> 2;
        smem[warp][col0 + 0] = acc00;
        smem[warp][col0 + 8] = acc01;
        smem[warp][col0 + 16] = acc10;
        smem[warp][col0 + 24] = acc11;
    }
    __syncthreads();

    if (warp == 0) {
        const float sum = (smem[0][lane] + smem[1][lane]) + (smem[2][lane] + smem[3][lane]);
        y_out_ptr[lane] = sum * 4096.0f;
    }
}

// Chunked active-expert PAIR1 inner-matrix dequantizer into [num_active, max_N, max_K] (BF16 or FP16).
// Grid: (max_N / 32, max_K / 16, num_active), Block: 64 threads (2 warps: sub 0 & sub 1).
template <typename OutT>
__global__ void pair1_moe_dequant_kernel(const uint32_t* __restrict__ trellis_u32,
                                         const int32_t* __restrict__ active_ids,
                                         const int64_t* __restrict__ trellis_u32_offs,
                                         const int32_t* __restrict__ expert_in_dim,
                                         const int32_t* __restrict__ expert_out_dim,
                                         const int32_t* __restrict__ expert_rate_n,
                                         OutT* __restrict__ out,
                                         int num_active, int max_N, int max_K, int E) {
    const int ai = blockIdx.z;
    const int k_tile = blockIdx.y;
    const int o_pair = blockIdx.x;
    const int sub = threadIdx.x >> 5;  // 0 or 1
    const int lane = threadIdx.x & 31;
    if (ai >= num_active) return;

    const int e = active_ids[ai];
    const int o_tile = o_pair * 2 + sub;
    const int col0 = lane >> 2;
    const int col1 = col0 + 8;
    const int row0 = (lane & 3) * 2;
    const int row2 = row0 + 8;

    OutT* base_out = out + static_cast<size_t>(ai) * static_cast<size_t>(max_N) * static_cast<size_t>(max_K);
    const int o0 = o_tile * 16 + col0;
    const int o1 = o_tile * 16 + col1;
    const int k0 = k_tile * 16 + row0;
    const int k2 = k_tile * 16 + row2;

    auto store_pair = [&](int o_idx, int k_idx, float a, float b) {
        OutT* dst = base_out + static_cast<size_t>(o_idx) * static_cast<size_t>(max_K) + static_cast<size_t>(k_idx);
        if constexpr (sizeof(OutT) == 2) {
            if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
                *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(a, b);
            } else {
                *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(a, b);
            }
        } else {
            *reinterpret_cast<float2*>(dst) = make_float2(a, b);
        }
    };

    if (e < 0 || e >= E || o_tile * 16 >= expert_out_dim[e] || k_tile * 16 >= expert_in_dim[e]) {
        store_pair(o0, k0, 0.0f, 0.0f);
        store_pair(o0, k2, 0.0f, 0.0f);
        store_pair(o1, k0, 0.0f, 0.0f);
        store_pair(o1, k2, 0.0f, 0.0f);
        return;
    }

    const int IT = expert_in_dim[e] >> 4;
    const uint32_t n = static_cast<uint32_t>(expert_rate_n[e]);
    const uint32_t W = n >> 1;
    const Pair1Row p = PAIR1_TABLE[(n - 24u) >> 1];
    const uint32_t* tile_u32 = trellis_u32 + trellis_u32_offs[e] +
                               ((static_cast<size_t>(o_pair) * static_cast<size_t>(IT) + static_cast<size_t>(k_tile)) * 2u +
                                static_cast<size_t>(sub)) *
                                   static_cast<size_t>(W);
    const uint32_t j_base = static_cast<uint32_t>(lane) * 4u;

    const float2 w0 = pair1_decode_pair_unscaled(pair1_window(tile_u32, W, n, j_base + 0u), p);
    const float2 w1 = pair1_decode_pair_unscaled(pair1_window(tile_u32, W, n, j_base + 1u), p);
    const float2 w2 = pair1_decode_pair_unscaled(pair1_window(tile_u32, W, n, j_base + 2u), p);
    const float2 w3 = pair1_decode_pair_unscaled(pair1_window(tile_u32, W, n, j_base + 3u), p);

    store_pair(o0, k0, w0.x * 4096.0f, w0.y * 4096.0f);
    store_pair(o0, k2, w1.x * 4096.0f, w1.y * 4096.0f);
    store_pair(o1, k0, w2.x * 4096.0f, w2.y * 4096.0f);
    store_pair(o1, k2, w3.x * 4096.0f, w3.y * 4096.0f);
}

}  // namespace

// ---- C ABI Exports -----------------------------------------------------------------------------

extern "C" SUSHI_API int sushi_sm64_fwht128_bf16(const void* x, void* y, int M, int K,
                                                 int col_offset, void* stream_ptr) {
    if (M <= 0 || K <= 0) return 0;
    if ((K & 127) != 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(K >> 7, M);
    sm64_fwht128_kernel<__nv_bfloat16><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<__nv_bfloat16*>(y), M, K, col_offset);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_sm64_fwht128_f32(const void* x, void* y, int M, int K,
                                                int col_offset, void* stream_ptr) {
    if (M <= 0 || K <= 0) return 0;
    if ((K & 127) != 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(K >> 7, M);
    sm64_fwht128_kernel<float><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const float*>(x),
        reinterpret_cast<float*>(y), M, K, col_offset);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_fast6_g1_dequant_bf16(const void* w, const void* scales, void* out,
                                                     int N, int K_words, int K, int col_offset,
                                                     void* stream_ptr) {
    if (N <= 0 || K <= 0) return 0;
    if ((K & 127) != 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(K >> 7, N);
    fast6_g1_dequant_bf16_kernel<<<grid, 32, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(w),
        reinterpret_cast<const float*>(scales),
        reinterpret_cast<__nv_bfloat16*>(out), N, K_words, K, col_offset);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_fast6_g1_dequant_rot_bf16(const void* w, void* out,
                                                         int N, int K_words, int K,
                                                         void* stream_ptr) {
    if (N <= 0 || K <= 0) return 0;
    if ((K & 127) != 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(K >> 7, (N + 3) / 4);
    fast6_g1_dequant_rot_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(w),
        reinterpret_cast<__nv_bfloat16*>(out), N, K_words, K);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_fast6_g1_gemv_bf16(const void* x_rot, const void* w,
                                                  const void* scales, void* y,
                                                  int M, int N, int K_words, int K,
                                                  int out_fp32, void* stream_ptr) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((K & 127) != 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid((N + 3) / 4, (M + 3) / 4);
    if (out_fp32) {
        fast6_g1_gemv_kernel<__nv_bfloat16, float><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_rot),
            reinterpret_cast<const uint32_t*>(w),
            reinterpret_cast<const float*>(scales),
            reinterpret_cast<float*>(y), M, N, K_words, K);
    } else {
        fast6_g1_gemv_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_rot),
            reinterpret_cast<const uint32_t*>(w),
            reinterpret_cast<const float*>(scales),
            reinterpret_cast<__nv_bfloat16*>(y), M, N, K_words, K);
    }
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_fast6_g1_gemv_f32(const void* x_rot, const void* w,
                                                 const void* scales, void* y,
                                                 int M, int N, int K_words, int K,
                                                 void* stream_ptr) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((K & 127) != 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid((N + 3) / 4, (M + 3) / 4);
    fast6_g1_gemv_kernel<float, float><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const float*>(x_rot),
        reinterpret_cast<const uint32_t*>(w),
        reinterpret_cast<const float*>(scales),
        reinterpret_cast<float*>(y), M, N, K_words, K);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_fast8_dequant_bf16(const void* w, const void* scales, void* out,
                                                  int N, int K, int G, int col_offset,
                                                  void* stream_ptr) {
    if (N <= 0 || K <= 0) return 0;
    if ((K & 127) != 0 || (G != 64 && G != 128)) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int g_shift = (G == 64) ? 6 : 7;
    dim3 grid(K >> 7, N);
    fast8_dequant_bf16_kernel<<<grid, 32, 0, stream>>>(
        reinterpret_cast<const int8_t*>(w),
        reinterpret_cast<const __half*>(scales),
        reinterpret_cast<__nv_bfloat16*>(out), N, K, g_shift, col_offset);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_fast8_dequant_rot_bf16(const void* w, const void* scales, void* out,
                                                      int N, int K, int G, void* stream_ptr) {
    if (N <= 0 || K <= 0) return 0;
    if ((K & 127) != 0 || (G != 64 && G != 128)) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int g_shift = (G == 64) ? 6 : 7;
    dim3 grid(K >> 7, (N + 3) / 4);
    fast8_dequant_rot_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const int8_t*>(w),
        reinterpret_cast<const __half*>(scales),
        reinterpret_cast<__nv_bfloat16*>(out), N, K, g_shift);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_fast8_gemv_bf16(const void* x_rot, const void* w,
                                               const void* scales, void* y,
                                               int M, int N, int K, int G,
                                               int out_fp32, void* stream_ptr) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((K & 127) != 0 || (G != 64 && G != 128)) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int g_shift = (G == 64) ? 6 : 7;
    dim3 grid((N + 3) / 4, (M + 3) / 4);
    if (out_fp32) {
        fast8_gemv_kernel<__nv_bfloat16, float><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_rot),
            reinterpret_cast<const int8_t*>(w),
            reinterpret_cast<const __half*>(scales),
            reinterpret_cast<float*>(y), M, N, K, g_shift);
    } else {
        fast8_gemv_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_rot),
            reinterpret_cast<const int8_t*>(w),
            reinterpret_cast<const __half*>(scales),
            reinterpret_cast<__nv_bfloat16*>(y), M, N, K, g_shift);
    }
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_fast8_gemv_f32(const void* x_rot, const void* w,
                                              const void* scales, void* y,
                                              int M, int N, int K, int G,
                                              void* stream_ptr) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((K & 127) != 0 || (G != 64 && G != 128)) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int g_shift = (G == 64) ? 6 : 7;
    dim3 grid((N + 3) / 4, (M + 3) / 4);
    fast8_gemv_kernel<float, float><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const float*>(x_rot),
        reinterpret_cast<const int8_t*>(w),
        reinterpret_cast<const __half*>(scales),
        reinterpret_cast<float*>(y), M, N, K, g_shift);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_pair1_moe_had_in_bf16(const void* x, const void* ids,
                                                     const void* suh_flat, const void* suh_offs,
                                                     const void* expert_in_dim, void* x_rot,
                                                     int R, int act_div, int max_K, int E,
                                                     void* stream_ptr) {
    if (R <= 0 || max_K <= 0) return 0;
    if ((max_K & 127) != 0 || act_div <= 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(max_K >> 7, R);
    pair1_moe_had_in_kernel<__nv_bfloat16><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const int32_t*>(ids),
        reinterpret_cast<const __half*>(suh_flat),
        reinterpret_cast<const int64_t*>(suh_offs),
        reinterpret_cast<const int32_t*>(expert_in_dim),
        reinterpret_cast<float*>(x_rot), R, act_div, max_K, E);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_pair1_moe_had_in_f32(const void* x, const void* ids,
                                                    const void* suh_flat, const void* suh_offs,
                                                    const void* expert_in_dim, void* x_rot,
                                                    int R, int act_div, int max_K, int E,
                                                    void* stream_ptr) {
    if (R <= 0 || max_K <= 0) return 0;
    if ((max_K & 127) != 0 || act_div <= 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(max_K >> 7, R);
    pair1_moe_had_in_kernel<float><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const float*>(x),
        reinterpret_cast<const int32_t*>(ids),
        reinterpret_cast<const __half*>(suh_flat),
        reinterpret_cast<const int64_t*>(suh_offs),
        reinterpret_cast<const int32_t*>(expert_in_dim),
        reinterpret_cast<float*>(x_rot), R, act_div, max_K, E);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_pair1_moe_had_out_f32(const void* y_rot, const void* ids,
                                                     const void* svh_flat, const void* svh_offs,
                                                     const void* expert_out_dim, void* y_out,
                                                     int R, int max_N, int E, void* stream_ptr) {
    if (R <= 0 || max_N <= 0) return 0;
    if ((max_N & 127) != 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(max_N >> 7, R);
    pair1_moe_had_out_f32_kernel<<<grid, 32, 0, stream>>>(
        reinterpret_cast<const float*>(y_rot),
        reinterpret_cast<const int32_t*>(ids),
        reinterpret_cast<const __half*>(svh_flat),
        reinterpret_cast<const int64_t*>(svh_offs),
        reinterpret_cast<const int32_t*>(expert_out_dim),
        reinterpret_cast<float*>(y_out), R, max_N, E);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_pair1_moe_gemv_core(const void* x_rot, const void* trellis_u32,
                                                   const void* ids, const void* trellis_u32_offs,
                                                   const void* expert_in_dim, const void* expert_out_dim,
                                                   const void* expert_rate_n, void* y_rot,
                                                   int R, int max_K, int max_N, int E,
                                                   void* stream_ptr) {
    if (R <= 0 || max_K <= 0 || max_N <= 0) return 0;
    if ((max_K & 15) != 0 || (max_N & 31) != 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(max_N >> 5, R);
    pair1_moe_gemv_core_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const float*>(x_rot),
        reinterpret_cast<const uint32_t*>(trellis_u32),
        reinterpret_cast<const int32_t*>(ids),
        reinterpret_cast<const int64_t*>(trellis_u32_offs),
        reinterpret_cast<const int32_t*>(expert_in_dim),
        reinterpret_cast<const int32_t*>(expert_out_dim),
        reinterpret_cast<const int32_t*>(expert_rate_n),
        reinterpret_cast<float*>(y_rot), R, max_K, max_N, E);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_pair1_moe_gemv_bf16(
    const void* x, const void* trellis_u32, const void* suh_flat, const void* svh_flat,
    const void* ids, const void* trellis_u32_offs, const void* suh_offs, const void* svh_offs,
    const void* expert_in_dim, const void* expert_out_dim, const void* expert_rate_n,
    void* x_rot_ws, void* y_rot_ws, void* y_out,
    int R, int act_div, int max_K, int max_N, int E, void* stream_ptr) {
    int err = sushi_pair1_moe_had_in_bf16(x, ids, suh_flat, suh_offs, expert_in_dim, x_rot_ws,
                                          R, act_div, max_K, E, stream_ptr);
    if (err != 0) return err;
    err = sushi_pair1_moe_gemv_core(x_rot_ws, trellis_u32, ids, trellis_u32_offs,
                                    expert_in_dim, expert_out_dim, expert_rate_n, y_rot_ws,
                                    R, max_K, max_N, E, stream_ptr);
    if (err != 0) return err;
    return sushi_pair1_moe_had_out_f32(y_rot_ws, ids, svh_flat, svh_offs, expert_out_dim, y_out,
                                       R, max_N, E, stream_ptr);
}

extern "C" SUSHI_API int sushi_pair1_moe_gemv_f32(
    const void* x, const void* trellis_u32, const void* suh_flat, const void* svh_flat,
    const void* ids, const void* trellis_u32_offs, const void* suh_offs, const void* svh_offs,
    const void* expert_in_dim, const void* expert_out_dim, const void* expert_rate_n,
    void* x_rot_ws, void* y_rot_ws, void* y_out,
    int R, int act_div, int max_K, int max_N, int E, void* stream_ptr) {
    int err = sushi_pair1_moe_had_in_f32(x, ids, suh_flat, suh_offs, expert_in_dim, x_rot_ws,
                                         R, act_div, max_K, E, stream_ptr);
    if (err != 0) return err;
    err = sushi_pair1_moe_gemv_core(x_rot_ws, trellis_u32, ids, trellis_u32_offs,
                                    expert_in_dim, expert_out_dim, expert_rate_n, y_rot_ws,
                                    R, max_K, max_N, E, stream_ptr);
    if (err != 0) return err;
    return sushi_pair1_moe_had_out_f32(y_rot_ws, ids, svh_flat, svh_offs, expert_out_dim, y_out,
                                       R, max_N, E, stream_ptr);
}

extern "C" SUSHI_API int sushi_pair1_moe_dequant_bf16(
    const void* trellis_u32, const void* active_ids, const void* trellis_u32_offs,
    const void* expert_in_dim, const void* expert_out_dim, const void* expert_rate_n,
    void* out_bf16, int num_active, int max_N, int max_K, int E, void* stream_ptr) {
    if (num_active <= 0 || max_N <= 0 || max_K <= 0) return 0;
    if ((max_N & 31) != 0 || (max_K & 15) != 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(max_N >> 5, max_K >> 4, num_active);
    pair1_moe_dequant_kernel<__nv_bfloat16><<<grid, 64, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(trellis_u32),
        reinterpret_cast<const int32_t*>(active_ids),
        reinterpret_cast<const int64_t*>(trellis_u32_offs),
        reinterpret_cast<const int32_t*>(expert_in_dim),
        reinterpret_cast<const int32_t*>(expert_out_dim),
        reinterpret_cast<const int32_t*>(expert_rate_n),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), num_active, max_N, max_K, E);
    return int(cudaGetLastError());
}

extern "C" SUSHI_API int sushi_pair1_moe_dequant_f16(
    const void* trellis_u32, const void* active_ids, const void* trellis_u32_offs,
    const void* expert_in_dim, const void* expert_out_dim, const void* expert_rate_n,
    void* out_f16, int num_active, int max_N, int max_K, int E, void* stream_ptr) {
    if (num_active <= 0 || max_N <= 0 || max_K <= 0) return 0;
    if ((max_N & 31) != 0 || (max_K & 15) != 0) return int(cudaErrorInvalidValue);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(max_N >> 5, max_K >> 4, num_active);
    pair1_moe_dequant_kernel<__half><<<grid, 64, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(trellis_u32),
        reinterpret_cast<const int32_t*>(active_ids),
        reinterpret_cast<const int64_t*>(trellis_u32_offs),
        reinterpret_cast<const int32_t*>(expert_in_dim),
        reinterpret_cast<const int32_t*>(expert_out_dim),
        reinterpret_cast<const int32_t*>(expert_rate_n),
        reinterpret_cast<__half*>(out_f16), num_active, max_N, max_K, E);
    return int(cudaGetLastError());
}

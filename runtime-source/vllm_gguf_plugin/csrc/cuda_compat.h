#pragma once

#ifdef USE_ROCM
  #include <hip/hip_runtime.h>
#endif

#ifdef USE_ROCM
struct Utils {
  static __host__ int get_warp_size() {
    static bool is_cached = false;
    static int result;

    if (!is_cached) {
      int device_id;
      cudaDeviceProp deviceProp;
      cudaGetDevice(&device_id);
      cudaGetDeviceProperties(&deviceProp, device_id);

      result = deviceProp.warpSize;
      is_cached = true;
    }

    return result;
  }

  static __device__ constexpr int get_warp_size() {
  #ifdef __GFX9__
    return 64;
  #else
    return 32;
  #endif
  }
};

  #define WARP_SIZE Utils::get_warp_size()
#else
  #define WARP_SIZE 32
#endif

#ifndef USE_ROCM
  #define VLLM_LDG(arg) __ldg(arg)
#else
  #define VLLM_LDG(arg) *(arg)
#endif

#ifndef USE_ROCM
  #define VLLM_SHFL_XOR_SYNC(var, lane_mask) \
    __shfl_xor_sync(uint32_t(-1), var, lane_mask)
  #define VLLM_SHFL_XOR_SYNC_WIDTH(var, lane_mask, width) \
    __shfl_xor_sync(uint32_t(-1), var, lane_mask, width)
#else
// __shfl_xor with a compile-time distance of 1, 2, 4, 8 or 16 across a whole wave32 wavefront: the swap inside the
// register file (DPP quad_perm / row_xmask, v_permlanex16_b32) instead of ds_bpermute's round trip through the LDS
// crossbar.  The same 32-bit values move to the same lanes; any other case (another distance or width, a runtime
// distance, wave64, 8-byte types) is HIP's __shfl_xor.
template <typename T>
__device__ __forceinline__ T vllm_rocm_shfl_xor(T var, int lane_mask,
                                                int width = __builtin_amdgcn_wavefrontsize()) {
  if constexpr (sizeof(T) == 4) {
    if (__builtin_constant_p(lane_mask) && __builtin_constant_p(width) && width == 32 &&
        __builtin_amdgcn_wavefrontsize() == 32 &&
        (lane_mask == 1 || lane_mask == 2 || lane_mask == 4 || lane_mask == 8 || lane_mask == 16)) {
      const int v = __builtin_bit_cast(int, var);
      int r;
      if (lane_mask == 1) {
        r = __builtin_amdgcn_update_dpp(0, v, 0xB1, 0xF, 0xF, false);   // quad_perm:[1,0,3,2]
      } else if (lane_mask == 2) {
        r = __builtin_amdgcn_update_dpp(0, v, 0x4E, 0xF, 0xF, false);   // quad_perm:[2,3,0,1]
      } else if (lane_mask == 4) {
        r = __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);  // row_xmask:4
      } else if (lane_mask == 8) {
        r = __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);  // row_xmask:8
      } else {
        r = int(__builtin_amdgcn_permlanex16(unsigned(v), unsigned(v), 0x76543210u, 0xfedcba98u, false, false));
      }
      return __builtin_bit_cast(T, r);
    }
  }
  return __shfl_xor(var, lane_mask, width);
}
  #define VLLM_SHFL_XOR_SYNC(var, lane_mask) vllm_rocm_shfl_xor(var, lane_mask)
  #define VLLM_SHFL_XOR_SYNC_WIDTH(var, lane_mask, width) \
    vllm_rocm_shfl_xor(var, lane_mask, width)
#endif

#ifndef USE_ROCM
  #define VLLM_SHFL_SYNC(var, src_lane) __shfl_sync(uint32_t(-1), var, src_lane)
#else
  #define VLLM_SHFL_SYNC(var, src_lane) __shfl(var, src_lane)
#endif

#ifndef USE_ROCM
  #define VLLM_SHFL_DOWN_SYNC(var, lane_delta) \
    __shfl_down_sync(uint32_t(-1), var, lane_delta)
#else
  #define VLLM_SHFL_DOWN_SYNC(var, lane_delta) __shfl_down(var, lane_delta)
#endif

#ifndef USE_ROCM
  #define VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(FUNC, VAL) \
    cudaFuncSetAttribute(FUNC, cudaFuncAttributeMaxDynamicSharedMemorySize, VAL)
#else
  #define VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(FUNC, VAL) \
    hipFuncSetAttribute(FUNC, hipFuncAttributeMaxDynamicSharedMemorySize, VAL)
#endif

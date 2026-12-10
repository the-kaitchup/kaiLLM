// SPDX-License-Identifier: Apache-2.0
// CUDA names for kaiLLM's native kernels on AMD GPUs (ROCm / HIP).
//
// The kernel sources stay exactly as they are for CUDA (their SHA-256 identifies the shipped CUDA binaries): the HIP
// build (native/hip_toolchain.py) puts this directory first on the include path, so their <cuda_runtime.h>,
// <cuda_fp16.h>, <cuda_bf16.h> and <cooperative_groups.h> are the one-line headers here, which include this file.
// Supported targets are RDNA 3 and later (gfx11xx, gfx12xx): the kernels are written for 32-lane warps, which these
// GPUs run natively (wave32; the loader checks the device's warp size), and use RDNA's int8 dot product.
//
// - Runtime API: the handful of cuda* names the kernels use, mapped one to one.
// - cudaLaunchKernelEx: programmatic dependent launch and thread-block clusters do not exist on AMD GPUs; the
//   kernels only ask for them on compute capability 9.0+ (see below), and the launch itself is a plain one.
// - Compute capability: the kernels gate NVIDIA-only paths (mma.sync / ldmatrix tensor cores, cp.async, programmatic
//   dependent launch, thread-block clusters) on the CUDA compute capability.  An AMD GPU has none of them, so a query
//   of the capability answers 0.0 and every such path stays off; the portable paths run.
// - __dp4a: RDNA 3's v_dot4_i32_iu8 with both operands signed, the same exact int32 dot product.
// - Warp shuffles: the 32-lane CUDA code maps one to one onto wave32; the *_sync forms take a 64-bit mask on HIP, so the
//   (full-warp) mask is dropped.
// - __fmul_rn / __fadd_rn / __fdiv_rn: CUDA never contracts them into an FMA; HIP's are plain operators that clang does
//   contract, which changes rounding.  These versions switch contraction off, so CUDA's meaning holds.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

// ---- runtime API -----------------------------------------------------------------------------------------------------
#define cudaStream_t hipStream_t
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaGetLastError hipGetLastError
#define cudaGetDevice hipGetDevice
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
template <typename Kernel>
inline hipError_t kai_hip_func_set_attribute(Kernel kernel, hipFuncAttribute attribute, int value) {
  return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), attribute, value);
}
#define cudaFuncSetAttribute kai_hip_func_set_attribute
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize

inline hipError_t kai_hip_device_attribute(int* value, hipDeviceAttribute_t attribute, int device) {
  if (attribute == hipDeviceAttributeComputeCapabilityMajor || attribute == hipDeviceAttributeComputeCapabilityMinor) {
    *value = 0;   // no NVIDIA architecture features (see the header comment)
    return hipSuccess;
  }
  return hipDeviceGetAttribute(value, attribute, device);
}
#define cudaDeviceGetAttribute kai_hip_device_attribute

// cudaLaunchKernelEx with its configuration and attributes (performance hints on NVIDIA GPUs: programmatic dependent
// launch; cluster dimensions, which no kernel reaches here because clusters need capability 9.0).
enum cudaLaunchAttributeID {
  cudaLaunchAttributeProgrammaticStreamSerialization = 1,
  cudaLaunchAttributeClusterDimension = 2,
};
struct cudaLaunchAttribute {
  cudaLaunchAttributeID id;
  struct {
    int programmaticStreamSerializationAllowed;
    struct { unsigned x, y, z; } clusterDim;
  } val;
};
struct cudaLaunchConfig_t {
  dim3 gridDim, blockDim;
  size_t dynamicSmemBytes;
  hipStream_t stream;
  cudaLaunchAttribute* attrs;
  unsigned numAttrs;
};
template <typename... KArgs, typename... Args>
inline hipError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* cfg, void (*kernel)(KArgs...), Args... args) {
  for (unsigned i = 0; i < cfg->numAttrs; ++i) {
    const auto& d = cfg->attrs[i].val.clusterDim;
    if (cfg->attrs[i].id == cudaLaunchAttributeClusterDimension && d.x * d.y * d.z > 1) return hipErrorNotSupported;
  }
  kernel<<<cfg->gridDim, cfg->blockDim, cfg->dynamicSmemBytes, cfg->stream>>>(args...);
  return hipGetLastError();
}

// ---- types -----------------------------------------------------------------------------------------------------------
#define __nv_bfloat16 __hip_bfloat16
#define __nv_bfloat162 __hip_bfloat162

__device__ __forceinline__ __hip_bfloat16 kai_float2bfloat16_rn(float f) { return __float2bfloat16(f); }
__device__ __forceinline__ __hip_bfloat162 kai_floats2bfloat162_rn(float a, float b) {
  return __hip_bfloat162{__float2bfloat16(a), __float2bfloat16(b)};
}
#define __float2bfloat16_rn kai_float2bfloat16_rn
#define __floats2bfloat162_rn kai_floats2bfloat162_rn
// __ldg (read-only global load) for the bfloat16 types, which HIP's own overloads leave out
__device__ __forceinline__ __hip_bfloat16 __ldg(const __hip_bfloat16* p) { return *p; }
__device__ __forceinline__ __hip_bfloat162 __ldg(const __hip_bfloat162* p) { return *p; }

// <cuda_fp8.h>: the FP8 E4M3 storage type and CUDA's conversion to it (round to nearest even; __NV_SATFINITE: beyond
// the largest finite value, 448, the result is +-448).  1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits, no
// infinities; 0x7f / 0xff are NaN.
typedef unsigned char __nv_fp8_storage_t;
struct __nv_fp8_e4m3 { __nv_fp8_storage_t __x; };
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };
__host__ __device__ __forceinline__ __nv_fp8_storage_t kai_float_to_e4m3_satfinite(float f) {
  union { float f; unsigned u; } bits;
  bits.f = f;
  const unsigned sign = (bits.u >> 24) & 0x80u;
  const unsigned magnitude = bits.u & 0x7fffffffu;
  if (magnitude > 0x7f800000u) return (__nv_fp8_storage_t)(sign | 0x7fu);            // NaN
  const int exponent = (int)(magnitude >> 23) - 127;
  if (exponent < -6) {                                                                // subnormal E4M3: steps of 2^-9
    bits.u = magnitude;
    return (__nv_fp8_storage_t)(sign | (unsigned)rintf(bits.f * 512.0f));             // 8 = the smallest normal
  }
  unsigned mantissa = (magnitude >> 20) & 7u;
  const unsigned rest = magnitude & 0xfffffu;
  mantissa += (rest > 0x80000u) || (rest == 0x80000u && (mantissa & 1u));
  const unsigned code = ((unsigned)(exponent + 7) << 3) + mantissa;                   // a carry moves into the exponent
  return (__nv_fp8_storage_t)(sign | (exponent > 8 || code > 0x7eu ? 0x7eu : code));
}
#define __nv_cvt_float_to_fp8(value, saturate, interpretation) kai_float_to_e4m3_satfinite(value)

// ---- arithmetic ------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float kai_fmul_rn(float a, float b) {
#pragma clang fp contract(off)
  return a * b;
}
__device__ __forceinline__ float kai_fadd_rn(float a, float b) {
#pragma clang fp contract(off)
  return a + b;
}
__device__ __forceinline__ float kai_fdiv_rn(float a, float b) {
#pragma clang fp contract(off)
  return a / b;
}
#define __fmul_rn kai_fmul_rn
#define __fadd_rn kai_fadd_rn
#define __fdiv_rn kai_fdiv_rn

// v_dot4_i32_iu8 (RDNA 3 / RDNA 4), both operands signed
#define __dp4a(a, b, c) __builtin_amdgcn_sudot4(true, (int)(a), true, (int)(b), (int)(c), false)

// ---- memory ----------------------------------------------------------------------------------------------------------
// __stcs (evict-first streaming store): a non-temporal store, component by component.
template <typename T>
__device__ __forceinline__ void kai_stcs(T* p, const T& v) { __builtin_nontemporal_store(v, p); }
__device__ __forceinline__ void kai_stcs(uint4* p, const uint4& v) {
  __builtin_nontemporal_store(v.x, &p->x);
  __builtin_nontemporal_store(v.y, &p->y);
  __builtin_nontemporal_store(v.z, &p->z);
  __builtin_nontemporal_store(v.w, &p->w);
}
#define __stcs kai_stcs

// ---- warp ------------------------------------------------------------------------------------------------------------
#define __shfl_sync(mask, ...) __shfl(__VA_ARGS__)
// __shfl_xor with a compile-time distance of 1, 2, 4, 8 or 16 across a whole wave32 wavefront: the swap inside the
// register file (DPP quad_perm / row_xmask, v_permlanex16_b32) instead of ds_bpermute's round trip through the LDS
// crossbar.  The same 32-bit values move to the same lanes; any other case (another distance or width, a runtime
// distance, wave64, 8-byte types) is HIP's __shfl_xor.
template <typename T>
__device__ __forceinline__ T kai_shfl_xor(T var, int lane_mask, int width = __builtin_amdgcn_wavefrontsize()) {
  if constexpr (sizeof(T) == 4) {
    if (__builtin_constant_p(lane_mask) && __builtin_constant_p(width) && width == 32 &&
        __builtin_amdgcn_wavefrontsize() == 32 &&
        (lane_mask == 1 || lane_mask == 2 || lane_mask == 4 || lane_mask == 8 || lane_mask == 16)) {
      const int v = __builtin_bit_cast(int, var);
      int r;
      if (lane_mask == 1) {
        r = __builtin_amdgcn_update_dpp(0, v, 0xB1, 0xF, 0xF, false);     // quad_perm:[1,0,3,2]
      } else if (lane_mask == 2) {
        r = __builtin_amdgcn_update_dpp(0, v, 0x4E, 0xF, 0xF, false);     // quad_perm:[2,3,0,1]
      } else if (lane_mask == 4) {
        r = __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);    // row_xmask:4
      } else if (lane_mask == 8) {
        r = __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);    // row_xmask:8
      } else {
        r = int(__builtin_amdgcn_permlanex16(unsigned(v), unsigned(v), 0x76543210u, 0xfedcba98u, false, false));
      }
      return __builtin_bit_cast(T, r);
    }
  }
  return __shfl_xor(var, lane_mask, width);
}
#define __shfl_xor_sync(mask, ...) kai_shfl_xor(__VA_ARGS__)
#define __shfl_down_sync(mask, ...) __shfl_down(__VA_ARGS__)
#define __shfl_up_sync(mask, ...) __shfl_up(__VA_ARGS__)
// The lanes of a wavefront run in lock step; the fences order their shared-memory accesses as CUDA's __syncwarp does.
__device__ __forceinline__ void kai_syncwarp() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
#define __syncwarp(...) kai_syncwarp()

// cooperative_groups: only the sm_90 cluster kernels use it, inside __CUDA_ARCH__ >= 900 (never on AMD GPUs).
namespace cooperative_groups {}

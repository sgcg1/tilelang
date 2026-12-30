#pragma once

#include <stdio.h>
#include <stdint.h>

// clang-format off
// acl/acl.h must come after the simt_api headers: acl_rt.h defines
// `struct dim3`, which conflicts with `using dim3 = cce::dim3` from
// simt_api/common_functions.h on dav-9201/9202.
#include "c_api/asc_simd.h"
#include "simt_api/asc_bf16.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_fp8.h"
#include "simt_api/asc_simt.h"
#include "acl/acl.h"
#include "tl_templates/ascend/ascend_fp8.h"
#include "tl_templates/ascend/numeric_limits.h"
#include "tl_templates/ascend/reduce.h"
#include "tl_templates/ascend/simd_inst.h"
// clang-format on

// Use standard unsigned types instead of macros to avoid conflicts with system
// headers
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;

// CANN 9.2 on Ascend 960 exposes the GM->L1 cache-control parameter as a
// raw uint8_t. Ascend 950 keeps the typed enum used by the other DMA APIs.
// Keep this compatibility local to the GM->L1 code-generation call site.
#if (__NPU_ARCH__ == 9201)
using tilelang_ascend_gm2l1_l2_cache_mode_t = uint8_t;
#else
using tilelang_ascend_gm2l1_l2_cache_mode_t = asc_load_l2_cache_mode;
#endif

#define TILELANG_CHECK(stmt)                                                   \
  do {                                                                         \
    aclError __err = (stmt);                                                   \
    if (__err != ACL_SUCCESS) {                                                \
      snprintf(error_buf, ERROR_BUF_SIZE, "%s:%d: aclError %d", __FILE__,      \
               __LINE__, (int)__err);                                          \
      return -1;                                                               \
    }                                                                          \
  } while (0)

#define TILELANG_CHECK_LAST_ERROR(kernel_name)                                 \
  do {                                                                         \
    auto __err = aclrtGetLastError(ACL_RT_THREAD_LEVEL);                       \
    if (__err) {                                                               \
      snprintf(error_buf, ERROR_BUF_SIZE, kernel_name ": aclError %d",         \
               (int)__err);                                                    \
      return -1;                                                               \
    }                                                                          \
  } while (0)

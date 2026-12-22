// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stddef.h>
#include <stdint.h>

#include "harness.h"
#include "zvt_common.h"

namespace cheriot_zvt {

void ZvtGemm2x2Fp32(const float *interleaved_a, const float *interleaved_b, float *out_c,
                    size_t ldc, size_t num_blocks, const float *preload_c, bool use_vtse) {
  const size_t te    = cheriot_harness::ReadVlenb();
  const size_t burst = 8 * te;

  if (preload_c != nullptr) {
    ZvtPreload2x2Tile32(reinterpret_cast<const uint32_t *>(preload_c), ldc);
  }

  // Configure SEW=32, TWIDEN=1 (mtwiden=1), altfmt=0.
  asm volatile(
      "msetmtypei 1, 2, 0\n\t"
      "msettm     zero, %[te]\n\t"
      "msettn     zero, %[te]\n\t"
      "msettk     zero, %[kmax]\n\t"
      :
      : [te] "r"(te), [kmax] "r"(kZvtFp32Kmax)
      : "memory");

  if (preload_c == nullptr) {
    asm volatile(
        "vtzero mt0\n\t"
        "vtzero mt4\n\t"
        "vtzero mt8\n\t"
        "vtzero mt12\n\t" ::
            : "memory");
  }

  if (num_blocks > 0) {
    const uint8_t *a_ptr   = reinterpret_cast<const uint8_t *>(interleaved_a);
    const uint8_t *b_ptr   = reinterpret_cast<const uint8_t *>(interleaved_b);
    const size_t num_pairs = num_blocks / 2;
    const size_t rem       = num_blocks % 2;

    // Prologue: load Step 0 into Slot 0 (A0|A1: v8..v15, B0|B1: v0..v7).
    asm volatile(
        "vl8r.v     v8, (%[a])\n\t"
        "cincoffset %[a], %[a], %[burst]\n\t"
        "vl8r.v     v0, (%[b])\n\t"
        "cincoffset %[b], %[b], %[burst]\n\t"
        : [a] "+&C"(a_ptr), [b] "+&C"(b_ptr)
        : [burst] "r"(burst)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "memory");

    if (num_pairs > 1) {
      size_t loop_count = num_pairs - 1;
      asm volatile(
          "1:\n\t"
          "vtfmm.tvv  mt0,  v8,  v0\n\t"
          "vl8r.v     v24, (%[a])\n\t"
          "cincoffset %[a], %[a], %[burst]\n\t"
          "vtfmm.tvv  mt4,  v8,  v4\n\t"
          "vl8r.v     v16, (%[b])\n\t"
          "cincoffset %[b], %[b], %[burst]\n\t"
          "vtfmm.tvv  mt8,  v12, v0\n\t"
          "vtfmm.tvv  mt12, v12, v4\n\t"
          "vtfmm.tvv  mt0,  v24, v16\n\t"
          "vl8r.v     v8,  (%[a])\n\t"
          "cincoffset %[a], %[a], %[burst]\n\t"
          "vtfmm.tvv  mt4,  v24, v20\n\t"
          "vl8r.v     v0,  (%[b])\n\t"
          "cincoffset %[b], %[b], %[burst]\n\t"
          "vtfmm.tvv  mt8,  v28, v16\n\t"
          "vtfmm.tvv  mt12, v28, v20\n\t"
          "addi       %[cnt], %[cnt], -1\n\t"
          "bnez       %[cnt], 1b\n\t"
          : [a] "+&C"(a_ptr), [b] "+&C"(b_ptr), [cnt] "+&r"(loop_count)
          : [burst] "r"(burst)
          : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
            "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
            "v26", "v27", "v28", "v29", "v30", "v31", "memory");
    }

    if (num_pairs >= 1) {
      asm volatile(
          "vtfmm.tvv  mt0,  v8,  v0\n\t"
          "vl8r.v     v24, (%[a])\n\t"
          "cincoffset %[a], %[a], %[burst]\n\t"
          "vtfmm.tvv  mt4,  v8,  v4\n\t"
          "vl8r.v     v16, (%[b])\n\t"
          "cincoffset %[b], %[b], %[burst]\n\t"
          "vtfmm.tvv  mt8,  v12, v0\n\t"
          "vtfmm.tvv  mt12, v12, v4\n\t"
          "vtfmm.tvv  mt0,  v24, v16\n\t"
          "vtfmm.tvv  mt4,  v24, v20\n\t"
          "vtfmm.tvv  mt8,  v28, v16\n\t"
          "vtfmm.tvv  mt12, v28, v20\n\t"
          : [a] "+&C"(a_ptr), [b] "+&C"(b_ptr)
          : [burst] "r"(burst)
          : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
            "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
            "v26", "v27", "v28", "v29", "v30", "v31", "memory");
    }

    if (rem > 0) {
      if (num_pairs > 0) {
        asm volatile(
            "vl8r.v     v8, (%[a])\n\t"
            "cincoffset %[a], %[a], %[burst]\n\t"
            "vl8r.v     v0, (%[b])\n\t"
            "cincoffset %[b], %[b], %[burst]\n\t"
            : [a] "+&C"(a_ptr), [b] "+&C"(b_ptr)
            : [burst] "r"(burst)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "memory");
      }
      asm volatile(
          "vtfmm.tvv mt0,  v8,  v0\n\t"
          "vtfmm.tvv mt4,  v8,  v4\n\t"
          "vtfmm.tvv mt8,  v12, v0\n\t"
          "vtfmm.tvv mt12, v12, v4\n\t" ::
              : "memory");
    }
  }

  uint32_t *out_u32 = reinterpret_cast<uint32_t *>(out_c);
  if (use_vtse) {
    ZvtStore2x2Vtse(out_u32, ldc);
  } else {
    ZvtStore2x2PairedRows(out_u32, ldc);
  }
}

// Single-tile partial-tail FP32 GEMM (M <= TE, N <= TE, arbitrary K).
// Loads A_t[k][0..M-1] and B[k][0..N-1] via msettn + vle32.v (never vsetvli
// after msetmtypei so mtype stays configured).
void ZvtGemmSingleFp32(const float *a_t, size_t lda, const float *b, size_t ldb, float *out_c,
                       size_t ldc, size_t m, size_t n, size_t k, const float *preload_c) {
  if (preload_c != nullptr) {
    ZvtPreloadTile32(0, reinterpret_cast<const uint32_t *>(preload_c), ldc, m, n);
  }

  asm volatile(
      "msetmtypei 1, 2, 0\n\t"
      "msettm     zero, %[m]\n\t"
      "msettn     zero, %[n]\n\t"
      "msettk     zero, %[kmax]\n\t"
      :
      : [m] "r"(m), [n] "r"(n), [kmax] "r"(kZvtFp32Kmax)
      : "memory");

  if (preload_c == nullptr) {
    asm volatile("vtzero mt0" ::: "memory");
  }

  const float *a_row    = a_t;
  const float *b_row    = b;
  const size_t a_stride = lda * sizeof(float);
  const size_t b_stride = ldb * sizeof(float);
  for (size_t kk = 0; kk < k; ++kk) {
    asm volatile(
        "msettn     zero, %[m]\n\t"
        "vle32.v    v8, (%[a])\n\t"
        "cincoffset %[a], %[a], %[as]\n\t"
        "msettn     zero, %[n]\n\t"
        "vle32.v    v0, (%[b])\n\t"
        "cincoffset %[b], %[b], %[bs]\n\t"
        "vtfmm.tvv  mt0, v8, v0\n\t"
        : [a] "+&C"(a_row), [b] "+&C"(b_row)
        : [m] "r"(m), [n] "r"(n), [as] "r"(a_stride), [bs] "r"(b_stride)
        : "v0", "v1", "v2", "v3", "v8", "v9", "v10", "v11", "memory");
  }

  ZvtStoreTile32(0, reinterpret_cast<uint32_t *>(out_c), ldc, m, n);
}

}  // namespace cheriot_zvt

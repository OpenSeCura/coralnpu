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
namespace {

template <bool kSignedA>
inline __attribute__((always_inline)) void RunInt8PingPong2x2(const uint8_t *interleaved_a,
                                                              const uint8_t *interleaved_b,
                                                              size_t num_blocks, bool signed_b,
                                                              const int32_t *preload_c,
                                                              size_t ldc) {
  const size_t te    = cheriot_harness::ReadVlenb();
  const size_t burst = 8 * te;

  if (preload_c != nullptr) {
    ZvtPreload2x2Tile32(reinterpret_cast<const uint32_t *>(preload_c), ldc);
  }

  // Configure SEW=8, TWIDEN=4 (mtwiden=3), altfmt = signed_b.
  if (signed_b) {
    asm volatile("msetmtypei 3, 0, 1" ::: "memory");
  } else {
    asm volatile("msetmtypei 3, 0, 0" ::: "memory");
  }
  asm volatile(
      "msettm zero, %[te]\n\t"
      "msettn zero, %[te]\n\t"
      "msettk zero, %[kmax]\n\t"
      :
      : [te] "r"(te), [kmax] "r"(kZvtInt8Kmax)
      : "memory");

  if (preload_c == nullptr) {
    asm volatile(
        "vtzero mt0\n\t"
        "vtzero mt4\n\t"
        "vtzero mt8\n\t"
        "vtzero mt12\n\t" ::
            : "memory");
  }

  if (num_blocks == 0) {
    return;
  }

  const uint8_t *a_ptr   = interleaved_a;
  const uint8_t *b_ptr   = interleaved_b;
  const size_t num_pairs = num_blocks / 2;
  const size_t rem       = num_blocks % 2;

  // Prologue: load Block 0 into Slot 0 (A: v0..v7, B: v8..v15).
  asm volatile(
      "vl8r.v     v0, (%[a])\n\t"
      "cincoffset %[a], %[a], %[burst]\n\t"
      "vl8r.v     v8, (%[b])\n\t"
      "cincoffset %[b], %[b], %[burst]\n\t"
      : [a] "+&C"(a_ptr), [b] "+&C"(b_ptr)
      : [burst] "r"(burst)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
        "v14", "v15", "memory");

#define EMIT_INT8_2X2_LOOP(OP)                                                                    \
  asm volatile("1:\n\t" OP                                                                        \
               "  mt0,  v0,  v8\n\t"                                                              \
               "vl8r.v     v16, (%[a])\n\t"                                                       \
               "cincoffset %[a], %[a], %[burst]\n\t" OP                                           \
               "  mt4,  v0,  v9\n\t"                                                              \
               "vl8r.v     v24, (%[b])\n\t"                                                       \
               "cincoffset %[b], %[b], %[burst]\n\t" OP "  mt8,  v1,  v8\n\t" OP                  \
               "  mt12, v1,  v9\n\t" OP                                                           \
               "  mt0,  v16, v24\n\t"                                                             \
               "vl8r.v     v0,  (%[a])\n\t"                                                       \
               "cincoffset %[a], %[a], %[burst]\n\t" OP                                           \
               "  mt4,  v16, v25\n\t"                                                             \
               "vl8r.v     v8,  (%[b])\n\t"                                                       \
               "cincoffset %[b], %[b], %[burst]\n\t" OP "  mt8,  v17, v24\n\t" OP                 \
               "  mt12, v17, v25\n\t"                                                             \
               "addi       %[cnt], %[cnt], -1\n\t"                                                \
               "bnez       %[cnt], 1b\n\t"                                                        \
               : [a] "+&C"(a_ptr), [b] "+&C"(b_ptr), [cnt] "+&r"(loop_count)                      \
               : [burst] "r"(burst)                                                               \
               : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", \
                 "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",     \
                 "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory")

#define EMIT_INT8_2X2_EPILOGUE(OP)                                                                \
  asm volatile(OP                                                                                 \
               "  mt0,  v0,  v8\n\t"                                                              \
               "vl8r.v     v16, (%[a])\n\t"                                                       \
               "cincoffset %[a], %[a], %[burst]\n\t" OP                                           \
               "  mt4,  v0,  v9\n\t"                                                              \
               "vl8r.v     v24, (%[b])\n\t"                                                       \
               "cincoffset %[b], %[b], %[burst]\n\t" OP "  mt8,  v1,  v8\n\t" OP                  \
               "  mt12, v1,  v9\n\t" OP "  mt0,  v16, v24\n\t" OP "  mt4,  v16, v25\n\t" OP       \
               "  mt8,  v17, v24\n\t" OP "  mt12, v17, v25\n\t"                                   \
               : [a] "+&C"(a_ptr), [b] "+&C"(b_ptr)                                               \
               : [burst] "r"(burst)                                                               \
               : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", \
                 "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",     \
                 "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory")

#define EMIT_INT8_2X2_TAIL(OP)                                                         \
  asm volatile(OP " mt0,  v0, v8\n\t" OP " mt4,  v0, v9\n\t" OP " mt8,  v1, v8\n\t" OP \
                  " mt12, v1, v9\n\t" ::                                               \
                      : "memory")

  if (num_pairs > 1) {
    size_t loop_count = num_pairs - 1;
    if constexpr (kSignedA) {
      EMIT_INT8_2X2_LOOP("vtmms.tvv");
    } else {
      EMIT_INT8_2X2_LOOP("vtmmu.tvv");
    }
  }

  if (num_pairs >= 1) {
    if constexpr (kSignedA) {
      EMIT_INT8_2X2_EPILOGUE("vtmms.tvv");
    } else {
      EMIT_INT8_2X2_EPILOGUE("vtmmu.tvv");
    }
  }

  if (rem > 0) {
    if (num_pairs > 0) {
      asm volatile(
          "vl8r.v     v0, (%[a])\n\t"
          "cincoffset %[a], %[a], %[burst]\n\t"
          "vl8r.v     v8, (%[b])\n\t"
          "cincoffset %[b], %[b], %[burst]\n\t"
          : [a] "+&C"(a_ptr), [b] "+&C"(b_ptr)
          : [burst] "r"(burst)
          : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
            "v14", "v15", "memory");
    }
    if constexpr (kSignedA) {
      EMIT_INT8_2X2_TAIL("vtmms.tvv");
    } else {
      EMIT_INT8_2X2_TAIL("vtmmu.tvv");
    }
  }

#undef EMIT_INT8_2X2_TAIL
#undef EMIT_INT8_2X2_EPILOGUE
#undef EMIT_INT8_2X2_LOOP
}

}  // namespace

void ZvtGemm2x2Int8(const uint8_t *interleaved_a, const uint8_t *interleaved_b, int32_t *out_c,
                    size_t ldc, size_t num_blocks, bool signed_a, bool signed_b,
                    const int32_t *preload_c, bool use_vtse) {
  if (signed_a) {
    RunInt8PingPong2x2</*kSignedA=*/true>(interleaved_a, interleaved_b, num_blocks, signed_b,
                                          preload_c, ldc);
  } else {
    RunInt8PingPong2x2</*kSignedA=*/false>(interleaved_a, interleaved_b, num_blocks, signed_b,
                                           preload_c, ldc);
  }
  uint32_t *out_u32 = reinterpret_cast<uint32_t *>(out_c);
  if (use_vtse) {
    ZvtStore2x2Vtse(out_u32, ldc);
  } else {
    ZvtStore2x2PairedRows(out_u32, ldc);
  }
}

// Single-tile partial-tail INT8 GEMM (M <= TE, N <= TE, arbitrary K).
// Loads A_t[k][0..M-1] and B[k][0..N-1] via msettn + vle8.v (never vsetvli
// after msetmtypei so mtype stays configured).
void ZvtGemmSingleInt8(const uint8_t *a_t, size_t lda, const uint8_t *b, size_t ldb, int32_t *out_c,
                       size_t ldc, size_t m, size_t n, size_t k, bool signed_a, bool signed_b,
                       const int32_t *preload_c) {
  if (preload_c != nullptr) {
    ZvtPreloadTile32(0, reinterpret_cast<const uint32_t *>(preload_c), ldc, m, n);
  }

  if (signed_b) {
    asm volatile("msetmtypei 3, 0, 1" ::: "memory");
  } else {
    asm volatile("msetmtypei 3, 0, 0" ::: "memory");
  }
  asm volatile(
      "msettm zero, %[m]\n\t"
      "msettn zero, %[n]\n\t"
      :
      : [m] "r"(m), [n] "r"(n)
      : "memory");

  if (preload_c == nullptr) {
    asm volatile("vtzero mt0" ::: "memory");
  }

  const uint8_t *a_row = a_t;
  const uint8_t *b_row = b;
  size_t k_rem         = k;
  while (k_rem > 0) {
    const size_t tk = k_rem > kZvtInt8Kmax ? kZvtInt8Kmax : k_rem;

    // Load tk rows of A_t into v0, v2, v4, v6 using msettn(m) + vle8.v.
    asm volatile("msettn zero, %[m]" : : [m] "r"(m) : "memory");
    asm volatile(
        "vle8.v     v0, (%[a])\n\t"
        "cincoffset %[a], %[a], %[lda]\n\t"
        : [a] "+&C"(a_row)
        : [lda] "r"(lda)
        : "v0", "memory");
    if (tk > 1) {
      asm volatile(
          "vle8.v     v2, (%[a])\n\t"
          "cincoffset %[a], %[a], %[lda]\n\t"
          : [a] "+&C"(a_row)
          : [lda] "r"(lda)
          : "v2", "memory");
    }
    if (tk > 2) {
      asm volatile(
          "vle8.v     v4, (%[a])\n\t"
          "cincoffset %[a], %[a], %[lda]\n\t"
          : [a] "+&C"(a_row)
          : [lda] "r"(lda)
          : "v4", "memory");
    }
    if (tk > 3) {
      asm volatile(
          "vle8.v     v6, (%[a])\n\t"
          "cincoffset %[a], %[a], %[lda]\n\t"
          : [a] "+&C"(a_row)
          : [lda] "r"(lda)
          : "v6", "memory");
    }

    // Load tk rows of B into v8, v10, v12, v14 using msettn(n) + vle8.v.
    asm volatile("msettn zero, %[n]" : : [n] "r"(n) : "memory");
    asm volatile(
        "vle8.v     v8, (%[b])\n\t"
        "cincoffset %[b], %[b], %[ldb]\n\t"
        : [b] "+&C"(b_row)
        : [ldb] "r"(ldb)
        : "v8", "memory");
    if (tk > 1) {
      asm volatile(
          "vle8.v     v10, (%[b])\n\t"
          "cincoffset %[b], %[b], %[ldb]\n\t"
          : [b] "+&C"(b_row)
          : [ldb] "r"(ldb)
          : "v10", "memory");
    }
    if (tk > 2) {
      asm volatile(
          "vle8.v     v12, (%[b])\n\t"
          "cincoffset %[b], %[b], %[ldb]\n\t"
          : [b] "+&C"(b_row)
          : [ldb] "r"(ldb)
          : "v12", "memory");
    }
    if (tk > 3) {
      asm volatile(
          "vle8.v     v14, (%[b])\n\t"
          "cincoffset %[b], %[b], %[ldb]\n\t"
          : [b] "+&C"(b_row)
          : [ldb] "r"(ldb)
          : "v14", "memory");
    }

    // tm == m and vl == n already hold; set tk and accumulate into mt0.
    if (signed_a) {
      asm volatile(
          "msettk    zero, %[tk]\n\t"
          "vtmms.tvv mt0, v0, v8\n\t"
          :
          : [tk] "r"(tk)
          : "memory");
    } else {
      asm volatile(
          "msettk    zero, %[tk]\n\t"
          "vtmmu.tvv mt0, v0, v8\n\t"
          :
          : [tk] "r"(tk)
          : "memory");
    }
    k_rem -= tk;
  }

  ZvtStoreTile32(0, reinterpret_cast<uint32_t *>(out_c), ldc, m, n);
}

}  // namespace cheriot_zvt

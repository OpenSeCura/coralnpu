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

uint32_t ZvtConfigureAndReadMtype(uint32_t tm, uint32_t tk) {
  uint32_t mtype = 0;
  asm volatile(
      "msetmtypei 1, 2, 0\n\t"
      "msettm     zero, %[tm]\n\t"
      "msettk     zero, %[tk]\n\t"
      "csrr       %[mt], mtype\n\t"
      : [mt] "=r"(mtype)
      : [tm] "r"(tm), [tk] "r"(tk)
      : "memory");
  return mtype;
}

uint32_t ZvtVsetResetAndReadMtype() {
  uint32_t mtype = 0;
  asm volatile(
      "vsetvli zero, zero, e8, m1, ta, ma\n\t"
      "csrr    %[mt], mtype\n\t"
      : [mt] "=r"(mtype)
      :
      : "memory");
  return mtype;
}

void ZvtDiscard() { asm volatile("vtdiscard" ::: "memory"); }

// 4-GPR pure-capability tile preload via vtle32.
void ZvtPreloadTile32(uint32_t tile, const uint32_t *src, size_t ldc, size_t tm, size_t tn) {
  if (tm == 0) {
    return;
  }
  const uint32_t te = cheriot_harness::ReadVlenb();
  asm volatile(
      "msetmtypei 1, 2, 0\n\t"
      "msettm     zero, %[te]\n\t"
      "msettn     zero, %[tn]\n\t"
      :
      : [te] "r"(te), [tn] "r"(tn)
      : "memory");

  uint32_t tss          = Tss(tile, kTssPatternRow, 0);
  const uint32_t *ptr   = src;
  const size_t stride_b = ldc * sizeof(uint32_t);
  size_t row_cnt        = tm;

  asm volatile(
      "1:\n\t"
      "vtle32     %[tss], (%[ptr])\n\t"
      "addi       %[tss], %[tss], 1\n\t"
      "cincoffset %[ptr], %[ptr], %[stride]\n\t"
      "addi       %[cnt], %[cnt], -1\n\t"
      "bnez       %[cnt], 1b\n\t"
      : [ptr] "+&C"(ptr), [tss] "+&r"(tss), [cnt] "+&r"(row_cnt)
      : [stride] "r"(stride_b)
      : "memory");
}

// 4-GPR pure-capability tile store via vtse32.
void ZvtStoreTile32(uint32_t tile, uint32_t *dst, size_t ldc, size_t tm, size_t tn) {
  if (tm == 0) {
    return;
  }
  const uint32_t te = cheriot_harness::ReadVlenb();
  asm volatile(
      "msetmtypei 1, 2, 0\n\t"
      "msettm     zero, %[te]\n\t"
      "msettn     zero, %[tn]\n\t"
      :
      : [te] "r"(te), [tn] "r"(tn)
      : "memory");

  uint32_t tss          = Tss(tile, kTssPatternRow, 0);
  uint32_t *ptr         = dst;
  const size_t stride_b = ldc * sizeof(uint32_t);
  size_t row_cnt        = tm;

  asm volatile(
      "1:\n\t"
      "vtse32     %[tss], (%[ptr])\n\t"
      "addi       %[tss], %[tss], 1\n\t"
      "cincoffset %[ptr], %[ptr], %[stride]\n\t"
      "addi       %[cnt], %[cnt], -1\n\t"
      "bnez       %[cnt], 1b\n\t"
      : [ptr] "+&C"(ptr), [tss] "+&r"(tss), [cnt] "+&r"(row_cnt)
      : [stride] "r"(stride_b)
      : "memory");
}

void ZvtPreload2x2Tile32(const uint32_t *src, size_t ldc) {
  const size_t te = cheriot_harness::ReadVlenb();
  ZvtPreloadTile32(0, src, ldc, te, te);
  ZvtPreloadTile32(4, src + te, ldc, te, te);
  ZvtPreloadTile32(8, src + te * ldc, ldc, te, te);
  ZvtPreloadTile32(12, src + te * ldc + te, ldc, te, te);
}

void ZvtStore2x2Vtse(uint32_t *dst, size_t ldc) {
  const size_t te = cheriot_harness::ReadVlenb();
  ZvtStoreTile32(0, dst, ldc, te, te);
  ZvtStoreTile32(4, dst + te, ldc, te, te);
  ZvtStoreTile32(8, dst + te * ldc, ldc, te, te);
  ZvtStoreTile32(12, dst + te * ldc + te, ldc, te, te);
}

// 7-GPR RV32E-safe paired-row 2x2 store using vtmv.v.t + vs8r.v bursts.
// Derives mt4/mt8/mt12 TSS values from tss0 + step inside the loop to keep
// scalar register pressure within RV32E limits.
void ZvtStore2x2PairedRows(uint32_t *dst, size_t ldc) {
  const size_t te = cheriot_harness::ReadVlenb();
  asm volatile(
      "msetmtypei 1, 2, 0\n\t"
      "msettm     zero, %[te]\n\t"
      "msettn     zero, %[te]\n\t"
      :
      : [te] "r"(te)
      : "memory");

  uint32_t *o0          = dst;
  uint32_t *o1          = dst + te * ldc;
  uint32_t tss0         = Tss(0, kTssPatternRow, 0);
  uint32_t tmp          = 0;
  const uint32_t step   = kTssTileStep4;
  const size_t stride_b = ldc * sizeof(uint32_t);
  size_t row_cnt        = te;

  asm volatile(
      "1:\n\t"
      "vtmv.v.t   v0, %[tss0]\n\t"
      "add        %[tmp], %[tss0], %[step]\n\t"
      "vtmv.v.t   v4, %[tmp]\n\t"
      "vs8r.v     v0, (%[o0])\n\t"
      "cincoffset %[o0], %[o0], %[stride]\n\t"
      "add        %[tmp], %[tmp], %[step]\n\t"
      "vtmv.v.t   v8, %[tmp]\n\t"
      "add        %[tmp], %[tmp], %[step]\n\t"
      "vtmv.v.t   v12, %[tmp]\n\t"
      "vs8r.v     v8, (%[o1])\n\t"
      "cincoffset %[o1], %[o1], %[stride]\n\t"
      "addi       %[tss0], %[tss0], 1\n\t"
      "addi       %[cnt], %[cnt], -1\n\t"
      "bnez       %[cnt], 1b\n\t"
      : [o0] "+&C"(o0), [o1] "+&C"(o1), [tss0] "+&r"(tss0), [tmp] "=&r"(tmp), [cnt] "+&r"(row_cnt)
      : [step] "r"(step), [stride] "r"(stride_b)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
        "v14", "v15", "memory");
}

// Exercises vtmv.t.v -> vtmv.v.t round-trip across a row or column slice using
// msettn + vle32.v / vse32.v (never vsetvli after msetmtypei).
void ZvtTileVtmvRoundtrip(const uint32_t *src, uint32_t *dst, size_t count, bool use_col) {
  const uint32_t pattern = use_col ? kTssPatternCol : kTssPatternRow;
  const uint32_t tss     = Tss(0, pattern, 3);
  asm volatile(
      "msetmtypei 1, 2, 0\n\t"
      "msettn     zero, %[cnt]\n\t"
      "vle32.v    v0, (%[src])\n\t"
      "vtmv.t.v   %[tss], v0\n\t"
      "vtmv.v.t   v8, %[tss]\n\t"
      "vse32.v    v8, (%[dst])\n\t"
      :
      : [cnt] "r"(count), [tss] "r"(tss), [src] "C"(src), [dst] "C"(dst)
      : "v0", "v1", "v2", "v3", "v8", "v9", "v10", "v11", "memory");
}

void ZvtVtle32SingleRow(uint32_t tss, const uint32_t *src, size_t tn) {
  asm volatile(
      "msetmtypei 1, 2, 0\n\t"
      "msettn     zero, %[tn]\n\t"
      "vtle32     %[tss], (%[src])\n\t"
      :
      : [tn] "r"(tn), [tss] "r"(tss), [src] "C"(src)
      : "memory");
}

void ZvtVtse32SingleRow(uint32_t tss, uint32_t *dst, size_t tn) {
  asm volatile(
      "msetmtypei 1, 2, 0\n\t"
      "msettn     zero, %[tn]\n\t"
      "vtse32     %[tss], (%[dst])\n\t"
      :
      : [tn] "r"(tn), [tss] "r"(tss), [dst] "C"(dst)
      : "memory");
}

}  // namespace cheriot_zvt

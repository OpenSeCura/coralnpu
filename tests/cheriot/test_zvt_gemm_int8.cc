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

namespace {

using ::cheriot_harness::AssertExactI32;
using ::cheriot_harness::AssertTrue;
using ::cheriot_harness::ExpectCheriTrap;
using ::cheriot_harness::kCanaryBits;
using ::cheriot_harness::kCapExBounds;
using ::cheriot_harness::kCapExPermitLoad;
using ::cheriot_harness::kCapExPermitStore;
using ::cheriot_harness::kCapExTag;
using ::cheriot_harness::MakeRoCap;
using ::cheriot_harness::MakeRwCap;
using ::cheriot_harness::MakeWoCap;
using ::cheriot_harness::NextPrng;
using ::cheriot_harness::ReadVlenb;
using ::cheriot_harness::UartPutDec;
using ::cheriot_harness::UartPuts;
using ::cheriot_zvt::kZvtInt8Kmax;
using ::cheriot_zvt::MtypeValue;
using ::cheriot_zvt::Tss;
using ::cheriot_zvt::ZvtConfigureAndReadMtype;
using ::cheriot_zvt::ZvtDiscard;
using ::cheriot_zvt::ZvtGemm2x2Int8;
using ::cheriot_zvt::ZvtGemmSingleInt8;
using ::cheriot_zvt::ZvtTileVtmvRoundtrip;
using ::cheriot_zvt::ZvtVsetResetAndReadMtype;
using ::cheriot_zvt::ZvtVtle32SingleRow;
using ::cheriot_zvt::ZvtVtse32SingleRow;

constexpr size_t kMaxTe      = 32;
constexpr size_t kMaxOutEdge = 2 * kMaxTe;
constexpr size_t kNumBlocks  = 5;  // K = 5 * 4 = 20 (2 pairs + 1 remainder).
constexpr size_t kSingleM    = 7;
constexpr size_t kSingleN    = 9;
constexpr size_t kSingleK    = 5;
constexpr int32_t kI32Canary = static_cast<int32_t>(kCanaryBits);

// Deterministic preload value P[r, c] recomputed on the fly to save 16 KiB stack.
inline int32_t PreloadVal(size_t r, size_t c) {
  return static_cast<int32_t>((r * 37U + c * 17U) - 500U);
}

inline int32_t ExtendByte(uint8_t byte, bool is_signed) {
  return is_signed ? static_cast<int32_t>(static_cast<int8_t>(byte)) : static_cast<int32_t>(byte);
}

// Verifies mtype CSR readout, vsetvli mtype reset, vtmv.t.v/vtmv.v.t row+col
// round-trips, and vtdiscard.
__attribute__((noinline)) void CheckZvtBaseOps() {
  const uint32_t mtype = ZvtConfigureAndReadMtype(/*tm=*/5, /*tk=*/1);
  AssertTrue(mtype == MtypeValue(/*tm=*/5, /*tk=*/1, /*mtwiden=*/1), 10,
             "csrr mtype mismatch after msetmtypei/msettm/msettk");

  const uint32_t reset_mtype = ZvtVsetResetAndReadMtype();
  AssertTrue(reset_mtype == 0U, 11, "vsetvli did not reset mtype to 0");

  alignas(64) uint32_t src[kMaxTe];
  alignas(64) uint32_t dst[kMaxTe];
  const size_t te = ReadVlenb();
  for (size_t i = 0; i < te; ++i) {
    src[i] = 0x10203000U + static_cast<uint32_t>(i * 7U);
    dst[i] = 0U;
  }

  for (int col_mode = 0; col_mode < 2; ++col_mode) {
    const bool use_col = col_mode != 0;
    for (size_t i = 0; i < te; ++i)
      dst[i] = 0U;
    ZvtTileVtmvRoundtrip(MakeRoCap(src, te), MakeRwCap(dst, te), te, use_col);
    for (size_t i = 0; i < te; ++i) {
      AssertTrue(dst[i] == src[i], use_col ? 13 : 12, "vtmv.t.v/vtmv.v.t round-trip mismatch");
    }
  }
  ZvtDiscard();
  UartPuts("PASS zvt_base_ops (mtype, vset_reset, vtmv row/col, vtdiscard)\n");
}

// Verifies 2x2 ping-pong INT8 GEMM (64x64 at VLEN=256, 32x32 at VLEN=128)
// across all 4 sign modes, vtzero vs vtle32 preload, vtse32 vs vtmv+vs8r stores,
// plus 2x2 CHERI bounds & permission traps.
__attribute__((noinline)) void Check2x2Int8AndTraps() {
  const size_t te         = ReadVlenb();
  const size_t out_edge   = 2 * te;
  const size_t out_elems  = out_edge * out_edge;
  const size_t burst      = 8 * te;
  const size_t in_bytes   = kNumBlocks * burst;
  constexpr size_t kMaxIn = kNumBlocks * 8 * kMaxTe;

  alignas(64) uint8_t buf_a[kMaxIn];
  alignas(64) uint8_t buf_b[kMaxIn];
  alignas(64) int32_t out_c[kMaxOutEdge * kMaxOutEdge + 16];
  int32_t row_ref[kMaxOutEdge];

  uint32_t seed = 0x31415926U;
  for (size_t i = 0; i < in_bytes; ++i) {
    buf_a[i] = static_cast<uint8_t>(NextPrng(&seed) & 0xFFU);
    buf_b[i] = static_cast<uint8_t>(NextPrng(&seed) & 0xFFU);
  }

  const uint8_t *cap_a = MakeRoCap(buf_a, in_bytes);
  const uint8_t *cap_b = MakeRoCap(buf_b, in_bytes);
  int32_t *cap_c       = MakeRwCap(out_c, out_elems);

  auto verify_2x2 = [&](bool signed_a, bool signed_b, bool preload, bool use_vtse,
                        uint32_t fail_code, const char *label) {
    if (preload) {
      for (size_t r = 0; r < out_edge; ++r) {
        for (size_t c = 0; c < out_edge; ++c) {
          out_c[r * out_edge + c] = PreloadVal(r, c);
        }
      }
    } else {
      for (size_t i = 0; i < out_elems; ++i)
        out_c[i] = 0;
    }
    out_c[out_elems] = kI32Canary;

    const int32_t *preload_cap = preload ? MakeRoCap(out_c, out_elems) : nullptr;
    ZvtGemm2x2Int8(cap_a, cap_b, cap_c, out_edge, kNumBlocks, signed_a, signed_b, preload_cap,
                   use_vtse);

    // Row-wise streaming scalar verification (256 B stack buffer).
    for (size_t r = 0; r < out_edge; ++r) {
      const size_t a_half = r / te;
      const size_t a_lane = r % te;
      for (size_t c = 0; c < out_edge; ++c) {
        const size_t b_half = c / te;
        const size_t b_lane = c % te;
        int32_t acc         = preload ? PreloadVal(r, c) : 0;
        for (size_t blk = 0; blk < kNumBlocks; ++blk) {
          const size_t base = blk * burst;
          for (size_t kk = 0; kk < kZvtInt8Kmax; ++kk) {
            const uint8_t a_byte = buf_a[base + (2 * kk + a_half) * te + a_lane];
            const uint8_t b_byte = buf_b[base + (2 * kk + b_half) * te + b_lane];
            acc += ExtendByte(a_byte, signed_a) * ExtendByte(b_byte, signed_b);
          }
        }
        row_ref[c] = acc;
      }
      AssertExactI32(&out_c[r * out_edge], row_ref, out_edge, fail_code,
                     "2x2 INT8 ZVT GEMM mismatch");
    }
    AssertTrue(out_c[out_elems] == kI32Canary, fail_code + 1,
               "2x2 INT8 ZVT GEMM corrupted trailing canary");
    UartPuts("PASS ");
    UartPuts(label);
    UartPuts(" (");
    UartPutDec(static_cast<uint32_t>(out_edge));
    UartPuts("x");
    UartPutDec(static_cast<uint32_t>(out_edge));
    UartPuts(", K=20)\n");
  };

  // Cover all 4 sign combinations, vtzero vs vtle32 preload, and both store paths.
  verify_2x2(/*signed_a=*/true, /*signed_b=*/true, /*preload=*/false, /*use_vtse=*/false, 20,
             "2x2_vtmms_ss_vtzero_vs8r");
  verify_2x2(/*signed_a=*/true, /*signed_b=*/false, /*preload=*/true, /*use_vtse=*/true, 22,
             "2x2_vtmms_su_preload_vtse");
  verify_2x2(/*signed_a=*/false, /*signed_b=*/false, /*preload=*/false, /*use_vtse=*/true, 24,
             "2x2_vtmmu_uu_vtzero_vtse");
  verify_2x2(/*signed_a=*/false, /*signed_b=*/true, /*preload=*/true, /*use_vtse=*/false, 26,
             "2x2_vtmmu_us_preload_vs8r");

  // 2x2 negative CHERI traps.
  // 1. vl8r.v OOB (-4 B) on A and B.
  const uint8_t *short_a = MakeRoCap(buf_a, in_bytes - 4);
  ExpectCheriTrap("2x2_vl8r_oob_a", 30, kCapExBounds, [&]() {
    ZvtGemm2x2Int8(short_a, cap_b, cap_c, out_edge, kNumBlocks, true, true, nullptr, false);
  });
  const uint8_t *short_b = MakeRoCap(buf_b, in_bytes - 4);
  ExpectCheriTrap("2x2_vl8r_oob_b", 35, kCapExBounds, [&]() {
    ZvtGemm2x2Int8(cap_a, short_b, cap_c, out_edge, kNumBlocks, true, true, nullptr, false);
  });
  // 2. vl8r.v WO-load trap on A.
  const uint8_t *wo_a = MakeWoCap(buf_a, in_bytes);
  ExpectCheriTrap("2x2_vl8r_wo_a", 40, kCapExPermitLoad, [&]() {
    ZvtGemm2x2Int8(wo_a, cap_b, cap_c, out_edge, kNumBlocks, true, true, nullptr, false);
  });
  // 3. vtle32 preload OOB (-1 row) and WO-load trap.
  const size_t short_c_elems = (out_edge - 1) * out_edge;
  const int32_t *short_pre_c = MakeRoCap(out_c, short_c_elems);
  ExpectCheriTrap("2x2_vtle32_oob", 45, kCapExBounds, [&]() {
    ZvtGemm2x2Int8(cap_a, cap_b, cap_c, out_edge, kNumBlocks, true, true, short_pre_c, true);
  });
  const int32_t *wo_pre_c = MakeWoCap(out_c, out_elems);
  ExpectCheriTrap("2x2_vtle32_wo", 50, kCapExPermitLoad, [&]() {
    ZvtGemm2x2Int8(cap_a, cap_b, cap_c, out_edge, kNumBlocks, true, true, wo_pre_c, true);
  });
  // 4. vtse32 store OOB (-1 row) & RO-store + untouched canaries.
  out_c[short_c_elems] = kI32Canary;
  int32_t *short_c     = MakeRwCap(out_c, short_c_elems);
  ExpectCheriTrap("2x2_vtse32_oob", 55, kCapExBounds, [&]() {
    ZvtGemm2x2Int8(cap_a, cap_b, short_c, out_edge, kNumBlocks, true, true, nullptr, true);
  });
  AssertTrue(out_c[short_c_elems] == kI32Canary, 59,
             "2x2 vtse32 OOB store corrupted canary past capability bound");
  out_c[0]      = kI32Canary;
  int32_t *ro_c = const_cast<int32_t *>(MakeRoCap(out_c, out_elems));
  ExpectCheriTrap("2x2_vtse32_ro", 60, kCapExPermitStore, [&]() {
    ZvtGemm2x2Int8(cap_a, cap_b, ro_c, out_edge, kNumBlocks, true, true, nullptr, true);
  });
  AssertTrue(out_c[0] == kI32Canary, 64, "2x2 vtse32 RO store modified read-only destination");
  // 5. vs8r.v paired-row store OOB (-1 row) & RO-store + untouched canaries.
  out_c[short_c_elems] = kI32Canary;
  ExpectCheriTrap("2x2_vs8r_oob", 65, kCapExBounds, [&]() {
    ZvtGemm2x2Int8(cap_a, cap_b, short_c, out_edge, kNumBlocks, true, true, nullptr, false);
  });
  AssertTrue(out_c[short_c_elems] == kI32Canary, 69,
             "2x2 vs8r OOB store corrupted canary past capability bound");
  out_c[0] = kI32Canary;
  ExpectCheriTrap("2x2_vs8r_ro", 70, kCapExPermitStore, [&]() {
    ZvtGemm2x2Int8(cap_a, cap_b, ro_c, out_edge, kNumBlocks, true, true, nullptr, false);
  });
  AssertTrue(out_c[0] == kI32Canary, 74, "2x2 vs8r RO store modified read-only destination");

  // Re-run positive check after trap recovery.
  verify_2x2(/*signed_a=*/true, /*signed_b=*/true, /*preload=*/false, /*use_vtse=*/false, 75,
             "2x2_vtmms_post_trap_rerun");
}

// Verifies compact (< 512 B, exact E=0) single-tile partial-tail INT8 GEMM
// (M=7, N=9, K=5) plus exact -4 B OOB and cnull tag traps.
__attribute__((noinline)) void CheckSingleTileInt8AndTraps() {
  constexpr size_t kLenA = kSingleK * kSingleM;  // 35 B (E=0)
  constexpr size_t kLenB = kSingleK * kSingleN;  // 45 B (E=0)
  constexpr size_t kLenC = kSingleM * kSingleN;  // 63 i32 = 252 B (E=0)

  alignas(64) uint8_t a_t[kLenA];
  alignas(64) uint8_t b[kLenB];
  alignas(64) int32_t out_c[kLenC + 1];
  alignas(64) int32_t preload_c[kLenC];
  int32_t expected[kLenC];

  uint32_t seed = 0x27182818U;
  for (size_t i = 0; i < kLenA; ++i)
    a_t[i] = static_cast<uint8_t>(NextPrng(&seed) & 0xFFU);
  for (size_t i = 0; i < kLenB; ++i)
    b[i] = static_cast<uint8_t>(NextPrng(&seed) & 0xFFU);
  for (size_t i = 0; i < kLenC; ++i)
    preload_c[i] = static_cast<int32_t>(i * 11U) - 300;

  const uint8_t *cap_a = MakeRoCap(a_t, kLenA);
  const uint8_t *cap_b = MakeRoCap(b, kLenB);
  int32_t *cap_c       = MakeRwCap(out_c, kLenC);

  for (int preload_mode = 0; preload_mode < 2; ++preload_mode) {
    const bool preload = preload_mode != 0;
    for (size_t i = 0; i < kLenC; ++i)
      out_c[i] = 0;
    out_c[kLenC] = kI32Canary;

    for (size_t m = 0; m < kSingleM; ++m) {
      for (size_t n = 0; n < kSingleN; ++n) {
        int32_t acc = preload ? preload_c[m * kSingleN + n] : 0;
        for (size_t k = 0; k < kSingleK; ++k) {
          acc += static_cast<int32_t>(static_cast<int8_t>(a_t[k * kSingleM + m])) *
                 static_cast<int32_t>(static_cast<int8_t>(b[k * kSingleN + n]));
        }
        expected[m * kSingleN + n] = acc;
      }
    }

    const int32_t *pre_cap = preload ? MakeRoCap(preload_c, kLenC) : nullptr;
    ZvtGemmSingleInt8(cap_a, kSingleM, cap_b, kSingleN, cap_c, kSingleN, kSingleM, kSingleN,
                      kSingleK, /*signed_a=*/true, /*signed_b=*/true, pre_cap);
    AssertExactI32(out_c, expected, kLenC, preload ? 82 : 80,
                   "single-tile INT8 partial-tail mismatch");
    AssertTrue(out_c[kLenC] == kI32Canary, preload ? 83 : 81,
               "single-tile INT8 corrupted trailing canary");
  }
  UartPuts("PASS single_tile_int8 (M=7, N=9, K=5, vtzero + preload)\n");

  // Exact -4 B OOB on vle8.v (A and B), vtle32 (preload), and vtse32 (store).
  const uint8_t *short_a = MakeRoCap(a_t, kLenA - 4);
  ExpectCheriTrap("single_vle8_oob_a", 85, kCapExBounds, [&]() {
    ZvtGemmSingleInt8(short_a, kSingleM, cap_b, kSingleN, cap_c, kSingleN, kSingleM, kSingleN,
                      kSingleK, true, true, nullptr);
  });
  const uint8_t *short_b = MakeRoCap(b, kLenB - 4);
  ExpectCheriTrap("single_vle8_oob_b", 90, kCapExBounds, [&]() {
    ZvtGemmSingleInt8(cap_a, kSingleM, short_b, kSingleN, cap_c, kSingleN, kSingleM, kSingleN,
                      kSingleK, true, true, nullptr);
  });
  const int32_t *short_pre = MakeRoCap(preload_c, kLenC - 1);
  ExpectCheriTrap("single_vtle32_oob", 95, kCapExBounds, [&]() {
    ZvtGemmSingleInt8(cap_a, kSingleM, cap_b, kSingleN, cap_c, kSingleN, kSingleM, kSingleN,
                      kSingleK, true, true, short_pre);
  });
  out_c[kLenC - 1] = kI32Canary;
  int32_t *short_c = MakeRwCap(out_c, kLenC - 1);
  ExpectCheriTrap("single_vtse32_oob", 100, kCapExBounds, [&]() {
    ZvtGemmSingleInt8(cap_a, kSingleM, cap_b, kSingleN, short_c, kSingleN, kSingleM, kSingleN,
                      kSingleK, true, true, nullptr);
  });
  AssertTrue(out_c[kLenC - 1] == kI32Canary, 104,
             "single-tile vtse32 -4 B OOB store corrupted canary");

  // cnull tag traps on vtle32 and vtse32.
  ExpectCheriTrap("vtle32_cnull", 105, kCapExTag,
                  [&]() { ZvtVtle32SingleRow(Tss(0, 0, 0), nullptr, 4); });
  ExpectCheriTrap("vtse32_cnull", 110, kCapExTag,
                  [&]() { ZvtVtse32SingleRow(Tss(0, 0, 0), nullptr, 4); });
}

}  // namespace

namespace cheriot_tests {

void RunZvtGemmInt8Tests() {
  CheckZvtBaseOps();
  Check2x2Int8AndTraps();
  CheckSingleTileInt8AndTraps();
}

}  // namespace cheriot_tests

#ifndef CHERIOT_NO_MAIN
extern "C" int main() {
  cheriot_harness::RunStandaloneSuite("zvt_gemm_int8", cheriot_tests::RunZvtGemmInt8Tests);
}
#endif

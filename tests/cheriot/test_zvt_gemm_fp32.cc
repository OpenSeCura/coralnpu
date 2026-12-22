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
using ::cheriot_harness::BitsToFloat;
using ::cheriot_harness::ExpectCheriTrap;
using ::cheriot_harness::FloatToBits;
using ::cheriot_harness::kCanaryBits;
using ::cheriot_harness::kCapExBounds;
using ::cheriot_harness::kCapExPermitLoad;
using ::cheriot_harness::kCapExPermitStore;
using ::cheriot_harness::kCapExTag;
using ::cheriot_harness::MakeRoCap;
using ::cheriot_harness::MakeRwCap;
using ::cheriot_harness::MakeWoCap;
using ::cheriot_harness::PrngFloat;
using ::cheriot_harness::ReadVlenb;
using ::cheriot_harness::UartPutDec;
using ::cheriot_harness::UartPuts;
using ::cheriot_zvt::MtypeValue;
using ::cheriot_zvt::Tss;
using ::cheriot_zvt::ZvtConfigureAndReadMtype;
using ::cheriot_zvt::ZvtDiscard;
using ::cheriot_zvt::ZvtGemm2x2Fp32;
using ::cheriot_zvt::ZvtGemmSingleFp32;
using ::cheriot_zvt::ZvtTileVtmvRoundtrip;
using ::cheriot_zvt::ZvtVsetResetAndReadMtype;
using ::cheriot_zvt::ZvtVtle32SingleRow;
using ::cheriot_zvt::ZvtVtse32SingleRow;

constexpr size_t kMaxTe       = 32;
constexpr size_t kMaxOutEdge  = 2 * kMaxTe;
constexpr size_t kNumBlocks   = 5;  // K = 5 (2 pairs + 1 remainder).
constexpr size_t kSingleM     = 7;
constexpr size_t kSingleN     = 9;
constexpr size_t kSingleK     = 5;
constexpr uint32_t kCanaryU32 = kCanaryBits;

// Non-FMA rounded FP32 multiply-accumulate matching Zvt v0.4 & VmTile.v.
// Uses volatile temporaries so clang never contracts prod + acc into fmadd.s.
inline float NonFmaAcc(float acc, float a, float b) {
  const volatile float prod = a * b;
  const volatile float sum  = acc + prod;
  return sum;
}

// Deterministic preload float recomputed on the fly to save 16 KiB stack.
inline float PreloadFloat(size_t r, size_t c) {
  const int32_t num = static_cast<int32_t>((r * 23U + c * 13U) % 257U) - 128;
  return static_cast<float>(num) * 0.0625f;
}

inline void AssertExactFp32Row(const float *actual, const float *expected, size_t n,
                               uint32_t fail_code, const char *msg) {
  AssertExactI32(reinterpret_cast<const int32_t *>(actual),
                 reinterpret_cast<const int32_t *>(expected), n, fail_code, msg);
}

// Verifies mtype CSR readout, vsetvli mtype reset, vtmv row/col round-trip,
// and vtdiscard.
__attribute__((noinline)) void CheckZvtBaseOps() {
  const uint32_t mtype = ZvtConfigureAndReadMtype(/*tm=*/6, /*tk=*/1);
  AssertTrue(mtype == MtypeValue(/*tm=*/6, /*tk=*/1, /*mtwiden=*/1), 10,
             "csrr mtype mismatch after msetmtypei/msettm/msettk");
  AssertTrue(ZvtVsetResetAndReadMtype() == 0U, 11, "vsetvli did not reset mtype to 0");

  alignas(64) uint32_t src[kMaxTe];
  alignas(64) uint32_t dst[kMaxTe];
  const size_t te = ReadVlenb();
  for (size_t i = 0; i < te; ++i) {
    src[i] = FloatToBits(static_cast<float>(i) * 0.5f - 4.0f);
    dst[i] = 0U;
  }
  ZvtTileVtmvRoundtrip(MakeRoCap(src, te), MakeRwCap(dst, te), te, /*use_col=*/false);
  for (size_t i = 0; i < te; ++i) {
    AssertTrue(dst[i] == src[i], 12, "vtmv row round-trip mismatch");
  }
  for (size_t i = 0; i < te; ++i)
    dst[i] = 0U;
  ZvtTileVtmvRoundtrip(MakeRoCap(src, te), MakeRwCap(dst, te), te, /*use_col=*/true);
  for (size_t i = 0; i < te; ++i) {
    AssertTrue(dst[i] == src[i], 13, "vtmv col round-trip mismatch");
  }
  ZvtDiscard();
  UartPuts("PASS zvt_base_ops (mtype, vset_reset, vtmv row/col, vtdiscard)\n");
}

// Verifies 2x2 ping-pong FP32 GEMM (64x64 at VLEN=256, 32x32 at VLEN=128),
// non-FMA rounding, vtzero vs vtle32 preload, vtse32 vs vtmv+vs8r stores, and
// 2x2 CHERI traps.
__attribute__((noinline)) void Check2x2Fp32AndTraps() {
  const size_t te         = ReadVlenb();
  const size_t out_edge   = 2 * te;
  const size_t out_elems  = out_edge * out_edge;
  const size_t step_elems = 2 * te;  // 8 * vlenb bytes / 4 = 2 * te floats.
  const size_t in_elems   = kNumBlocks * step_elems;
  constexpr size_t kMaxIn = kNumBlocks * 2 * kMaxTe;

  alignas(64) float buf_a[kMaxIn];
  alignas(64) float buf_b[kMaxIn];
  alignas(64) float out_c[kMaxOutEdge * kMaxOutEdge + 16];
  float row_ref[kMaxOutEdge];

  uint32_t seed = 0x16180339U;
  for (size_t i = 0; i < in_elems; ++i) {
    buf_a[i] = PrngFloat(&seed, 1.5f);
    buf_b[i] = PrngFloat(&seed, 1.5f);
  }

  const float *cap_a = MakeRoCap(buf_a, in_elems);
  const float *cap_b = MakeRoCap(buf_b, in_elems);
  float *cap_c       = MakeRwCap(out_c, out_elems);

  auto verify_2x2 = [&](bool preload, bool use_vtse, uint32_t fail_code, const char *label) {
    if (preload) {
      for (size_t r = 0; r < out_edge; ++r) {
        for (size_t c = 0; c < out_edge; ++c) {
          out_c[r * out_edge + c] = PreloadFloat(r, c);
        }
      }
    } else {
      for (size_t i = 0; i < out_elems; ++i)
        out_c[i] = 0.0f;
    }
    out_c[out_elems] = BitsToFloat(kCanaryU32);

    const float *preload_cap = preload ? MakeRoCap(out_c, out_elems) : nullptr;
    ZvtGemm2x2Fp32(cap_a, cap_b, cap_c, out_edge, kNumBlocks, preload_cap, use_vtse);

    // Row-wise streaming bit-exact non-FMA scalar verification (256 B buffer).
    for (size_t r = 0; r < out_edge; ++r) {
      for (size_t c = 0; c < out_edge; ++c) {
        float acc = preload ? PreloadFloat(r, c) : 0.0f;
        for (size_t k = 0; k < kNumBlocks; ++k) {
          acc = NonFmaAcc(acc, buf_a[k * step_elems + r], buf_b[k * step_elems + c]);
        }
        row_ref[c] = acc;
      }
      AssertExactFp32Row(&out_c[r * out_edge], row_ref, out_edge, fail_code,
                         "2x2 FP32 ZVT GEMM bit-exact mismatch");
    }
    AssertTrue(FloatToBits(out_c[out_elems]) == kCanaryU32, fail_code + 1,
               "2x2 FP32 ZVT GEMM corrupted trailing canary");
    UartPuts("PASS ");
    UartPuts(label);
    UartPuts(" (");
    UartPutDec(static_cast<uint32_t>(out_edge));
    UartPuts("x");
    UartPutDec(static_cast<uint32_t>(out_edge));
    UartPuts(", K=5)\n");
  };

  verify_2x2(/*preload=*/false, /*use_vtse=*/false, 20, "2x2_vtfmm_vtzero_vs8r");
  verify_2x2(/*preload=*/true, /*use_vtse=*/true, 22, "2x2_vtfmm_preload_vtse");

  // 2x2 negative CHERI traps.
  // 1. vl8r.v OOB (-4 B = -1 float) on A and B.
  const float *short_a = MakeRoCap(buf_a, in_elems - 1);
  ExpectCheriTrap("2x2_vl8r_oob_a", 30, kCapExBounds, [&]() {
    ZvtGemm2x2Fp32(short_a, cap_b, cap_c, out_edge, kNumBlocks, nullptr, false);
  });
  const float *short_b = MakeRoCap(buf_b, in_elems - 1);
  ExpectCheriTrap("2x2_vl8r_oob_b", 35, kCapExBounds, [&]() {
    ZvtGemm2x2Fp32(cap_a, short_b, cap_c, out_edge, kNumBlocks, nullptr, false);
  });
  // 2. vl8r.v WO-load trap on A.
  const float *wo_a = MakeWoCap(buf_a, in_elems);
  ExpectCheriTrap("2x2_vl8r_wo_a", 40, kCapExPermitLoad, [&]() {
    ZvtGemm2x2Fp32(wo_a, cap_b, cap_c, out_edge, kNumBlocks, nullptr, false);
  });
  // 3. vtle32 preload OOB (-1 row) and WO-load trap.
  const size_t short_c_elems = (out_edge - 1) * out_edge;
  const float *short_pre_c   = MakeRoCap(out_c, short_c_elems);
  ExpectCheriTrap("2x2_vtle32_oob", 45, kCapExBounds, [&]() {
    ZvtGemm2x2Fp32(cap_a, cap_b, cap_c, out_edge, kNumBlocks, short_pre_c, true);
  });
  const float *wo_pre_c = MakeWoCap(out_c, out_elems);
  ExpectCheriTrap("2x2_vtle32_wo", 50, kCapExPermitLoad, [&]() {
    ZvtGemm2x2Fp32(cap_a, cap_b, cap_c, out_edge, kNumBlocks, wo_pre_c, true);
  });
  // 4. vtse32 store OOB (-1 row) & RO-store + untouched canaries.
  out_c[short_c_elems] = BitsToFloat(kCanaryU32);
  float *short_c       = MakeRwCap(out_c, short_c_elems);
  ExpectCheriTrap("2x2_vtse32_oob", 55, kCapExBounds, [&]() {
    ZvtGemm2x2Fp32(cap_a, cap_b, short_c, out_edge, kNumBlocks, nullptr, true);
  });
  AssertTrue(FloatToBits(out_c[short_c_elems]) == kCanaryU32, 59,
             "2x2 vtse32 OOB store corrupted canary past capability bound");
  out_c[0]    = BitsToFloat(kCanaryU32);
  float *ro_c = const_cast<float *>(MakeRoCap(out_c, out_elems));
  ExpectCheriTrap("2x2_vtse32_ro", 60, kCapExPermitStore, [&]() {
    ZvtGemm2x2Fp32(cap_a, cap_b, ro_c, out_edge, kNumBlocks, nullptr, true);
  });
  AssertTrue(FloatToBits(out_c[0]) == kCanaryU32, 64,
             "2x2 vtse32 RO store modified read-only destination");
  // 5. vs8r.v paired-row store OOB (-1 row) & RO-store + untouched canaries.
  out_c[short_c_elems] = BitsToFloat(kCanaryU32);
  ExpectCheriTrap("2x2_vs8r_oob", 65, kCapExBounds, [&]() {
    ZvtGemm2x2Fp32(cap_a, cap_b, short_c, out_edge, kNumBlocks, nullptr, false);
  });
  AssertTrue(FloatToBits(out_c[short_c_elems]) == kCanaryU32, 69,
             "2x2 vs8r OOB store corrupted canary past capability bound");
  out_c[0] = BitsToFloat(kCanaryU32);
  ExpectCheriTrap("2x2_vs8r_ro", 70, kCapExPermitStore, [&]() {
    ZvtGemm2x2Fp32(cap_a, cap_b, ro_c, out_edge, kNumBlocks, nullptr, false);
  });
  AssertTrue(FloatToBits(out_c[0]) == kCanaryU32, 74,
             "2x2 vs8r RO store modified read-only destination");

  verify_2x2(/*preload=*/false, /*use_vtse=*/false, 75, "2x2_vtfmm_post_trap_rerun");
}

// Verifies compact (< 512 B, exact E=0) single-tile partial-tail FP32 GEMM
// (M=7, N=9, K=5) including non-FMA discriminating case, exact -4 B OOB, and
// cnull tag traps.
__attribute__((noinline)) void CheckSingleTileFp32AndTraps() {
  constexpr size_t kLenA = kSingleK * kSingleM;  // 35 f32 = 140 B (E=0)
  constexpr size_t kLenB = kSingleK * kSingleN;  // 45 f32 = 180 B (E=0)
  constexpr size_t kLenC = kSingleM * kSingleN;  // 63 f32 = 252 B (E=0)

  alignas(64) float a_t[kLenA];
  alignas(64) float b[kLenB];
  alignas(64) float out_c[kLenC + 1];
  alignas(64) float preload_c[kLenC];
  float expected[kLenC];

  uint32_t seed = 0x57721566U;
  for (size_t i = 0; i < kLenA; ++i)
    a_t[i] = PrngFloat(&seed, 1.5f);
  for (size_t i = 0; i < kLenB; ++i)
    b[i] = PrngFloat(&seed, 1.5f);
  for (size_t i = 0; i < kLenC; ++i)
    preload_c[i] = PrngFloat(&seed, 1.0f);

  // Explicit non-FMA check at (0, 0) for k=0 (rest zeroed at (0, 0)):
  // preload = -1.0f, a_t[0,0] = 1 + 2^-13, b[0,0] = 1 - 2^-13 -> +0.0f.
  preload_c[0] = -1.0f;
  a_t[0]       = 1.0f + (1.0f / 8192.0f);
  b[0]         = 1.0f - (1.0f / 8192.0f);
  for (size_t k = 1; k < kSingleK; ++k) {
    a_t[k * kSingleM] = 0.0f;
  }

  const float *cap_a = MakeRoCap(a_t, kLenA);
  const float *cap_b = MakeRoCap(b, kLenB);
  float *cap_c       = MakeRwCap(out_c, kLenC);

  for (int preload_mode = 0; preload_mode < 2; ++preload_mode) {
    const bool preload = preload_mode != 0;
    for (size_t i = 0; i < kLenC; ++i)
      out_c[i] = 0.0f;
    out_c[kLenC] = BitsToFloat(kCanaryU32);

    for (size_t m = 0; m < kSingleM; ++m) {
      for (size_t n = 0; n < kSingleN; ++n) {
        float acc = preload ? preload_c[m * kSingleN + n] : 0.0f;
        for (size_t k = 0; k < kSingleK; ++k) {
          acc = NonFmaAcc(acc, a_t[k * kSingleM + m], b[k * kSingleN + n]);
        }
        expected[m * kSingleN + n] = acc;
      }
    }

    const float *pre_cap = preload ? MakeRoCap(preload_c, kLenC) : nullptr;
    ZvtGemmSingleFp32(cap_a, kSingleM, cap_b, kSingleN, cap_c, kSingleN, kSingleM, kSingleN,
                      kSingleK, pre_cap);
    AssertExactFp32Row(out_c, expected, kLenC, preload ? 82 : 80,
                       "single-tile FP32 partial-tail mismatch");
    if (preload) {
      AssertTrue(FloatToBits(out_c[0]) == 0U, 84,
                 "single-tile FP32 non-FMA discriminating case failed");
    }
    AssertTrue(FloatToBits(out_c[kLenC]) == kCanaryU32, preload ? 83 : 81,
               "single-tile FP32 corrupted trailing canary");
  }
  UartPuts("PASS single_tile_fp32 (M=7, N=9, K=5, non-FMA + vtzero + preload)\n");

  // Exact -4 B OOB on vle32.v (A and B), vtle32 (preload), and vtse32 (store).
  const float *short_a = MakeRoCap(a_t, kLenA - 1);
  ExpectCheriTrap("single_vle32_oob_a", 85, kCapExBounds, [&]() {
    ZvtGemmSingleFp32(short_a, kSingleM, cap_b, kSingleN, cap_c, kSingleN, kSingleM, kSingleN,
                      kSingleK, nullptr);
  });
  const float *short_b = MakeRoCap(b, kLenB - 1);
  ExpectCheriTrap("single_vle32_oob_b", 90, kCapExBounds, [&]() {
    ZvtGemmSingleFp32(cap_a, kSingleM, short_b, kSingleN, cap_c, kSingleN, kSingleM, kSingleN,
                      kSingleK, nullptr);
  });
  const float *short_pre = MakeRoCap(preload_c, kLenC - 1);
  ExpectCheriTrap("single_vtle32_oob", 95, kCapExBounds, [&]() {
    ZvtGemmSingleFp32(cap_a, kSingleM, cap_b, kSingleN, cap_c, kSingleN, kSingleM, kSingleN,
                      kSingleK, short_pre);
  });
  out_c[kLenC - 1] = BitsToFloat(kCanaryU32);
  float *short_c   = MakeRwCap(out_c, kLenC - 1);
  ExpectCheriTrap("single_vtse32_oob", 100, kCapExBounds, [&]() {
    ZvtGemmSingleFp32(cap_a, kSingleM, cap_b, kSingleN, short_c, kSingleN, kSingleM, kSingleN,
                      kSingleK, nullptr);
  });
  AssertTrue(FloatToBits(out_c[kLenC - 1]) == kCanaryU32, 104,
             "single-tile vtse32 -4 B OOB store corrupted canary");

  // cnull tag traps on vtle32 and vtse32.
  ExpectCheriTrap("vtle32_cnull", 105, kCapExTag,
                  [&]() { ZvtVtle32SingleRow(Tss(0, 0, 0), nullptr, 4); });
  ExpectCheriTrap("vtse32_cnull", 110, kCapExTag,
                  [&]() { ZvtVtse32SingleRow(Tss(0, 0, 0), nullptr, 4); });
}

}  // namespace

namespace cheriot_tests {

void RunZvtGemmFp32Tests() {
  CheckZvtBaseOps();
  Check2x2Fp32AndTraps();
  CheckSingleTileFp32AndTraps();
}

}  // namespace cheriot_tests

#ifndef CHERIOT_NO_MAIN
extern "C" int main() {
  cheriot_harness::RunStandaloneSuite("zvt_gemm_fp32", cheriot_tests::RunZvtGemmFp32Tests);
}
#endif

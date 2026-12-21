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

extern "C" {
void rvv_gemv_1d_bf16(const __bf16 *__restrict__ A, const __bf16 *__restrict__ B,
                      __bf16 *__restrict__ C, int K, int N);
void rvv_tiled_matmul_2d_bf16(const __bf16 *__restrict__ A, const __bf16 *__restrict__ B,
                              __bf16 *__restrict__ C, int M, int K, int N);
}

namespace {

using ::cheriot_harness::AsBf16;
using ::cheriot_harness::AssertExactBf16;
using ::cheriot_harness::AssertTrue;
using ::cheriot_harness::Bf16ToFloat;
using ::cheriot_harness::CheckBf16HelpersSelfTest;
using ::cheriot_harness::ExpectCheriTrap;
using ::cheriot_harness::FloatToBf16Rne;
using ::cheriot_harness::kCanaryBf16Bits;
using ::cheriot_harness::kCapExBounds;
using ::cheriot_harness::kCapExPermitLoad;
using ::cheriot_harness::kCapExPermitStore;
using ::cheriot_harness::MakeRoCap;
using ::cheriot_harness::MakeRwCap;
using ::cheriot_harness::MakeWoCap;
using ::cheriot_harness::PrngBf16;
using ::cheriot_harness::UartPuts;

// Shapes chosen for exact 2-byte CHERIoT compressed bounds (E <= 1) while
// covering e16m4 main loops (vfwmaccbf16.vf -> f32m8), e16m2 tails, and odd-M
// single-row tails at both VLEN = 256 and VLEN = 128.
constexpr int kGemvK  = 5;
constexpr int kGemvN  = 69;  // B = 345 (690 B, E=1), C = 69 (138 B, E=0).
constexpr int kTiledM = 3;
constexpr int kTiledK = 5;
constexpr int kTiledN = 37;  // A = 15 (30 B), B = 185 (370 B), C = 111 (222 B).

constexpr size_t kMaxA = static_cast<size_t>(kTiledM * kTiledK);
constexpr size_t kMaxB = static_cast<size_t>(kGemvK * kGemvN);
constexpr size_t kMaxC = static_cast<size_t>(kTiledM * kTiledN);

alignas(64) uint16_t g_a[kMaxA];
alignas(64) uint16_t g_b[kMaxB];
alignas(64) uint16_t g_c[kMaxC + 1];
alignas(64) uint16_t g_expected[kMaxC];

// Computes exact scalar BF16 matmul with FP32 FMA accumulation and RNE narrow.
void ScalarBf16Matmul(const uint16_t *a, const uint16_t *b, uint16_t *c, int m_dim, int k_dim,
                      int n_dim) {
  for (int m = 0; m < m_dim; ++m) {
    for (int n = 0; n < n_dim; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < k_dim; ++k) {
        acc = __builtin_fmaf(Bf16ToFloat(a[m * k_dim + k]), Bf16ToFloat(b[k * n_dim + n]), acc);
      }
      c[m * n_dim + n] = FloatToBf16Rne(acc);
    }
  }
}

// Verifies rvv_gemv_1d_bf16 bit-exact on exact-bounded capabilities.
void CheckGemv1d() {
  constexpr size_t kLenA = static_cast<size_t>(kGemvK);
  constexpr size_t kLenB = static_cast<size_t>(kGemvK * kGemvN);
  constexpr size_t kLenC = static_cast<size_t>(kGemvN);

  uint32_t seed = 0x2468ace1U;
  for (size_t i = 0; i < kLenA; ++i)
    g_a[i] = PrngBf16(&seed, 1.0f);
  for (size_t i = 0; i < kLenB; ++i)
    g_b[i] = PrngBf16(&seed, 1.0f);
  for (size_t i = 0; i < kLenC; ++i)
    g_c[i] = 0U;
  g_c[kLenC] = kCanaryBf16Bits;

  ScalarBf16Matmul(g_a, g_b, g_expected, /*m_dim=*/1, kGemvK, kGemvN);

  const uint16_t *cap_a = MakeRoCap(g_a, kLenA);
  const uint16_t *cap_b = MakeRoCap(g_b, kLenB);
  uint16_t *cap_c       = MakeRwCap(g_c, kLenC);

  rvv_gemv_1d_bf16(AsBf16(cap_a), AsBf16(cap_b), AsBf16(cap_c), kGemvK, kGemvN);

  AssertExactBf16(g_c, g_expected, kLenC, 10, "gemv_1d_bf16 exact mismatch");
  AssertTrue(g_c[kLenC] == kCanaryBf16Bits, 11, "gemv_1d_bf16 corrupted trailing canary");
  UartPuts("PASS positive_gemv_1d (K=5, N=69)\n");
}

// Verifies rvv_tiled_matmul_2d_bf16 bit-exact on exact-bounded capabilities.
void CheckTiled2d() {
  constexpr size_t kLenA = static_cast<size_t>(kTiledM * kTiledK);
  constexpr size_t kLenB = static_cast<size_t>(kTiledK * kTiledN);
  constexpr size_t kLenC = static_cast<size_t>(kTiledM * kTiledN);

  uint32_t seed = 0x13579bdfU;
  for (size_t i = 0; i < kLenA; ++i)
    g_a[i] = PrngBf16(&seed, 1.0f);
  for (size_t i = 0; i < kLenB; ++i)
    g_b[i] = PrngBf16(&seed, 1.0f);
  for (size_t i = 0; i < kLenC; ++i)
    g_c[i] = 0U;
  g_c[kLenC] = kCanaryBf16Bits;

  ScalarBf16Matmul(g_a, g_b, g_expected, kTiledM, kTiledK, kTiledN);

  const uint16_t *cap_a = MakeRoCap(g_a, kLenA);
  const uint16_t *cap_b = MakeRoCap(g_b, kLenB);
  uint16_t *cap_c       = MakeRwCap(g_c, kLenC);

  rvv_tiled_matmul_2d_bf16(AsBf16(cap_a), AsBf16(cap_b), AsBf16(cap_c), kTiledM, kTiledK, kTiledN);

  AssertExactBf16(g_c, g_expected, kLenC, 12, "tiled_matmul_2d_bf16 exact mismatch");
  AssertTrue(g_c[kLenC] == kCanaryBf16Bits, 13, "tiled_matmul_2d_bf16 corrupted trailing canary");
  UartPuts("PASS positive_tiled_2d (M=3, K=5, N=37)\n");
}

// Verifies six exact 2-byte CHERI bounds and permission traps across scalar
// cflh loads on A and vector vle16/vse16 accesses on B and C.
void CheckNegativeTraps() {
  // 1–3. gemv_1d traps on scalar A (cflh OOB & WO) and vector B (vle16 OOB).
  {
    constexpr size_t kLenA = static_cast<size_t>(kGemvK);
    constexpr size_t kLenB = static_cast<size_t>(kGemvK * kGemvN);
    constexpr size_t kLenC = static_cast<size_t>(kGemvN);
    const uint16_t *cap_a  = MakeRoCap(g_a, kLenA);
    const uint16_t *cap_b  = MakeRoCap(g_b, kLenB);
    uint16_t *cap_c        = MakeRwCap(g_c, kLenC);

    // 1. Scalar cflh OOB load on A (4 BF16 = 8 B; faults at k = 4).
    const uint16_t *short_a = MakeRoCap(g_a, kLenA - 1);
    ExpectCheriTrap("gemv_oob_load_a", 20, kCapExBounds, [&]() {
      rvv_gemv_1d_bf16(AsBf16(short_a), AsBf16(cap_b), AsBf16(cap_c), kGemvK, kGemvN);
    });

    // 2. Scalar cflh write-only load trap on A (faults at k = 0).
    const uint16_t *wo_a = MakeWoCap(g_a, kLenA);
    ExpectCheriTrap("gemv_wo_load_a", 25, kCapExPermitLoad, [&]() {
      rvv_gemv_1d_bf16(AsBf16(wo_a), AsBf16(cap_b), AsBf16(cap_c), kGemvK, kGemvN);
    });

    // 3. Vector vle16.v OOB load on B (344 BF16 = 688 B, exact E = 1).
    const uint16_t *short_b = MakeRoCap(g_b, kLenB - 1);
    ExpectCheriTrap("gemv_oob_load_b", 30, kCapExBounds, [&]() {
      rvv_gemv_1d_bf16(AsBf16(cap_a), AsBf16(short_b), AsBf16(cap_c), kGemvK, kGemvN);
    });
  }

  // 4–6. tiled_2d traps on B and C.
  constexpr size_t kLenA = static_cast<size_t>(kTiledM * kTiledK);
  constexpr size_t kLenB = static_cast<size_t>(kTiledK * kTiledN);
  constexpr size_t kLenC = static_cast<size_t>(kTiledM * kTiledN);

  const uint16_t *cap_a = MakeRoCap(g_a, kLenA);
  const uint16_t *cap_b = MakeRoCap(g_b, kLenB);
  uint16_t *cap_c       = MakeRwCap(g_c, kLenC);

  const uint16_t *short_b = MakeRoCap(g_b, kLenB - 1);
  ExpectCheriTrap("tiled_oob_load_b", 40, kCapExBounds, [&]() {
    rvv_tiled_matmul_2d_bf16(AsBf16(cap_a), AsBf16(short_b), AsBf16(cap_c), kTiledM, kTiledK,
                             kTiledN);
  });

  g_c[kLenC - 1]    = kCanaryBf16Bits;
  uint16_t *short_c = MakeRwCap(g_c, kLenC - 1);
  ExpectCheriTrap("tiled_oob_store_c", 50, kCapExBounds, [&]() {
    rvv_tiled_matmul_2d_bf16(AsBf16(cap_a), AsBf16(cap_b), AsBf16(short_c), kTiledM, kTiledK,
                             kTiledN);
  });
  AssertTrue(g_c[kLenC - 1] == kCanaryBf16Bits, 55,
             "tiled_2d bf16 OOB store corrupted canary past capability bound");

  g_c[0]         = kCanaryBf16Bits;
  uint16_t *ro_c = const_cast<uint16_t *>(MakeRoCap(g_c, kLenC));
  ExpectCheriTrap("tiled_ro_store_c", 60, kCapExPermitStore, [&]() {
    rvv_tiled_matmul_2d_bf16(AsBf16(cap_a), AsBf16(cap_b), AsBf16(ro_c), kTiledM, kTiledK, kTiledN);
  });
  AssertTrue(g_c[0] == kCanaryBf16Bits, 65,
             "tiled_2d bf16 RO store modified read-only destination");
}

}  // namespace

namespace cheriot_tests {

// Runs all BF16 matmul positive and negative CHERI tests.
void RunBf16MatmulTests() {
  CheckBf16HelpersSelfTest(8);
  UartPuts("PASS bf16_helpers_self_check\n");
  CheckGemv1d();
  CheckTiled2d();
  CheckNegativeTraps();
  CheckGemv1d();
  CheckTiled2d();
}

}  // namespace cheriot_tests

#ifndef CHERIOT_NO_MAIN
extern "C" int main() {
  cheriot_harness::RunStandaloneSuite("bf16_matmul", cheriot_tests::RunBf16MatmulTests);
}
#endif

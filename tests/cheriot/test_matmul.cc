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
void rvv_gemv_1d_f32(const float *__restrict__ A, const float *__restrict__ B,
                     float *__restrict__ C, int K, int N);
void rvv_tiled_matmul_2d_f32(const float *__restrict__ A, const float *__restrict__ B,
                             float *__restrict__ C, int M, int K, int N);
}

namespace {

using ::cheriot_harness::AssertAllClose;
using ::cheriot_harness::AssertTrue;
using ::cheriot_harness::BitsToFloat;
using ::cheriot_harness::ExpectCheriTrap;
using ::cheriot_harness::FloatToBits;
using ::cheriot_harness::kCanaryBits;
using ::cheriot_harness::kCapExBounds;
using ::cheriot_harness::kCapExPermitStore;
using ::cheriot_harness::MakeRoCap;
using ::cheriot_harness::MakeRwCap;
using ::cheriot_harness::PrngFloat;
using ::cheriot_harness::UartPuts;

// Shapes chosen for exact CHERIoT compressed bounds (E = 0..2) while covering
// m8 main loops, multi-iteration m4 tails, and odd-M tail rows at VLEN=256/128.
constexpr int kGemvK  = 5;
constexpr int kGemvN  = 100;  // B = 2000 B (E=2), C = 400 B (E=0).
constexpr int kTiledM = 3;
constexpr int kTiledK = 5;
constexpr int kTiledN = 37;  // B = 740 B (E=1), C = 444 B (E=0).

constexpr size_t kMaxA = static_cast<size_t>(kTiledM * kTiledK);
constexpr size_t kMaxB = static_cast<size_t>(kGemvK * kGemvN);
constexpr size_t kMaxC = static_cast<size_t>(kTiledM * kTiledN);
constexpr float kTol   = 1e-4f;

alignas(64) float g_a[kMaxA];
alignas(64) float g_b[kMaxB];
alignas(64) float g_c[kMaxC + 1];
alignas(64) float g_expected[kMaxC];

// Computes scalar FP32 matrix multiplication C = A * B.
void ScalarMatmul(const float *a, const float *b, float *c, int m_dim, int k_dim, int n_dim) {
  for (int m = 0; m < m_dim; ++m) {
    for (int n = 0; n < n_dim; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < k_dim; ++k) {
        acc += a[m * k_dim + k] * b[k * n_dim + n];
      }
      c[m * n_dim + n] = acc;
    }
  }
}

// Verifies rvv_gemv_1d_f32 on exact-bounded buffers against ScalarMatmul.
void CheckGemv1d() {
  constexpr size_t kLenA = static_cast<size_t>(kGemvK);
  constexpr size_t kLenB = static_cast<size_t>(kGemvK * kGemvN);
  constexpr size_t kLenC = static_cast<size_t>(kGemvN);

  uint32_t seed = 0x2468ace1U;
  for (size_t i = 0; i < kLenA; ++i)
    g_a[i] = PrngFloat(&seed, 1.0f);
  for (size_t i = 0; i < kLenB; ++i)
    g_b[i] = PrngFloat(&seed, 1.0f);
  for (size_t i = 0; i < kLenC; ++i)
    g_c[i] = 0.0f;
  g_c[kLenC] = BitsToFloat(kCanaryBits);

  ScalarMatmul(g_a, g_b, g_expected, /*m_dim=*/1, kGemvK, kGemvN);

  const float *cap_a = MakeRoCap(g_a, kLenA);
  const float *cap_b = MakeRoCap(g_b, kLenB);
  float *cap_c       = MakeRwCap(g_c, kLenC);

  rvv_gemv_1d_f32(cap_a, cap_b, cap_c, kGemvK, kGemvN);

  AssertAllClose(g_c, g_expected, kLenC, kTol, kTol, 10, "gemv_1d_f32 numerical mismatch");
  AssertTrue(FloatToBits(g_c[kLenC]) == kCanaryBits, 11, "gemv_1d_f32 corrupted trailing canary");
  UartPuts("PASS positive_gemv_1d (K=5, N=100)\n");
}

// Verifies rvv_tiled_matmul_2d_f32 on exact-bounded buffers against ScalarMatmul.
void CheckTiled2d() {
  constexpr size_t kLenA = static_cast<size_t>(kTiledM * kTiledK);
  constexpr size_t kLenB = static_cast<size_t>(kTiledK * kTiledN);
  constexpr size_t kLenC = static_cast<size_t>(kTiledM * kTiledN);

  uint32_t seed = 0x13579bdfU;
  for (size_t i = 0; i < kLenA; ++i)
    g_a[i] = PrngFloat(&seed, 1.0f);
  for (size_t i = 0; i < kLenB; ++i)
    g_b[i] = PrngFloat(&seed, 1.0f);
  for (size_t i = 0; i < kLenC; ++i)
    g_c[i] = 0.0f;
  g_c[kLenC] = BitsToFloat(kCanaryBits);

  ScalarMatmul(g_a, g_b, g_expected, kTiledM, kTiledK, kTiledN);

  const float *cap_a = MakeRoCap(g_a, kLenA);
  const float *cap_b = MakeRoCap(g_b, kLenB);
  float *cap_c       = MakeRwCap(g_c, kLenC);

  rvv_tiled_matmul_2d_f32(cap_a, cap_b, cap_c, kTiledM, kTiledK, kTiledN);

  AssertAllClose(g_c, g_expected, kLenC, kTol, kTol, 12, "tiled_matmul_2d_f32 numerical mismatch");
  AssertTrue(FloatToBits(g_c[kLenC]) == kCanaryBits, 13,
             "tiled_matmul_2d_f32 corrupted trailing canary");
  UartPuts("PASS positive_tiled_2d (M=3, K=5, N=37)\n");
}

// Verifies four CHERI bounds and permission traps across gemv_1d and tiled_2d.
void CheckNegativeTraps() {
  // 1. gemv_1d OOB vector load on B (499 floats = 1996 B, exact E = 2).
  {
    const float *cap_a   = MakeRoCap(g_a, static_cast<size_t>(kGemvK));
    const float *short_b = MakeRoCap(g_b, static_cast<size_t>(kGemvK * kGemvN - 1));
    float *cap_c         = MakeRwCap(g_c, static_cast<size_t>(kGemvN));
    ExpectCheriTrap("gemv_oob_load_b", 20, kCapExBounds,
                    [&]() { rvv_gemv_1d_f32(cap_a, short_b, cap_c, kGemvK, kGemvN); });
  }

  // 2–4. tiled_2d traps on B and C.
  constexpr size_t kLenA = static_cast<size_t>(kTiledM * kTiledK);
  constexpr size_t kLenB = static_cast<size_t>(kTiledK * kTiledN);
  constexpr size_t kLenC = static_cast<size_t>(kTiledM * kTiledN);

  const float *cap_a = MakeRoCap(g_a, kLenA);
  const float *cap_b = MakeRoCap(g_b, kLenB);
  float *cap_c       = MakeRwCap(g_c, kLenC);

  const float *short_b = MakeRoCap(g_b, kLenB - 1);
  ExpectCheriTrap("tiled_oob_load_b", 30, kCapExBounds, [&]() {
    rvv_tiled_matmul_2d_f32(cap_a, short_b, cap_c, kTiledM, kTiledK, kTiledN);
  });

  g_c[kLenC - 1] = BitsToFloat(kCanaryBits);
  float *short_c = MakeRwCap(g_c, kLenC - 1);
  ExpectCheriTrap("tiled_oob_store_c", 40, kCapExBounds, [&]() {
    rvv_tiled_matmul_2d_f32(cap_a, cap_b, short_c, kTiledM, kTiledK, kTiledN);
  });
  AssertTrue(FloatToBits(g_c[kLenC - 1]) == kCanaryBits, 45,
             "tiled_2d OOB store corrupted canary past capability bound");

  g_c[0]      = BitsToFloat(kCanaryBits);
  float *ro_c = const_cast<float *>(MakeRoCap(g_c, kLenC));
  ExpectCheriTrap("tiled_ro_store_c", 50, kCapExPermitStore, [&]() {
    rvv_tiled_matmul_2d_f32(cap_a, cap_b, ro_c, kTiledM, kTiledK, kTiledN);
  });
  AssertTrue(FloatToBits(g_c[0]) == kCanaryBits, 55,
             "tiled_2d RO store modified read-only destination");
}

}  // namespace

namespace cheriot_tests {

// Runs all FP32 matmul positive and negative CHERI tests.
void RunMatmulTests() {
  CheckGemv1d();
  CheckTiled2d();
  CheckNegativeTraps();
  CheckGemv1d();
  CheckTiled2d();
}

}  // namespace cheriot_tests

#ifndef CHERIOT_NO_MAIN
extern "C" int main() {
  cheriot_harness::RunStandaloneSuite("matmul", cheriot_tests::RunMatmulTests);
}
#endif

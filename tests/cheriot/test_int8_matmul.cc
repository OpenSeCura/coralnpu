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
void rvv_gemv_int8(const int8_t *__restrict__ A, const int8_t *__restrict__ B,
                   int32_t *__restrict__ C, size_t K, size_t N);
void rvv_matmul_int8(const int8_t *__restrict__ A, const int8_t *__restrict__ B,
                     int32_t *__restrict__ C, size_t M, size_t K, size_t N);
}

namespace {

using ::cheriot_harness::AssertExactI32;
using ::cheriot_harness::AssertTrue;
using ::cheriot_harness::ExpectCheriTrap;
using ::cheriot_harness::kCanaryBits;
using ::cheriot_harness::kCapExBounds;
using ::cheriot_harness::kCapExPermitLoad;
using ::cheriot_harness::kCapExPermitStore;
using ::cheriot_harness::MakeRoCap;
using ::cheriot_harness::MakeRwCap;
using ::cheriot_harness::MakeWoCap;
using ::cheriot_harness::PrngInt8;
using ::cheriot_harness::UartPuts;

// Exact CHERIoT compressed-bounds shapes covering N-main, multi-iter N-tail,
// pure N < vlmax_e8m4 tail, K-main + K-tail, and misaligned row start A + 5.
constexpr size_t kGemvK      = 5;
constexpr size_t kGemvN      = 228;  // B = 1140 B (E=2), C = 912 B (E=1).
constexpr size_t kTailK      = 5;
constexpr size_t kTailN      = 37;  // B = 185 B (E=0), C = 148 B (E=0), N < vlmax_e8m4.
constexpr size_t kMatmulM    = 3;
constexpr size_t kMatmulK    = 5;
constexpr size_t kMatmulN    = 130;  // B = 650 B (E=1), C = 1560 B (E=2), row m=1 at A+5.
constexpr int32_t kI32Canary = static_cast<int32_t>(kCanaryBits);

constexpr size_t kMaxA = kMatmulM * kMatmulK;
constexpr size_t kMaxB = kGemvK * kGemvN;
constexpr size_t kMaxC = kMatmulM * kMatmulN;

// Keep A, B, C in .bss (~2.8 KiB, within CHERIoT's 4 KiB cgp direct-access
// window) and hold expected on the stack so lld emits zero .got entries.
alignas(64) int8_t g_a[kMaxA];
alignas(64) int8_t g_b[kMaxB];
alignas(64) int32_t g_c[kMaxC + 1];

// Computes exact scalar int8 x int8 -> int32 matrix multiplication.
void ScalarInt8Matmul(const int8_t *a, const int8_t *b, int32_t *c, size_t m_dim, size_t k_dim,
                      size_t n_dim) {
  for (size_t m = 0; m < m_dim; ++m) {
    for (size_t n = 0; n < n_dim; ++n) {
      int32_t acc = 0;
      for (size_t k = 0; k < k_dim; ++k) {
        acc += static_cast<int32_t>(a[m * k_dim + k]) * static_cast<int32_t>(b[k * n_dim + n]);
      }
      c[m * n_dim + n] = acc;
    }
  }
}

// Verifies rvv_gemv_int8 on exact-bounded buffers against ScalarInt8Matmul.
void CheckGemv(size_t k_dim, size_t n_dim, uint32_t seed, uint32_t fail_code, const char *label) {
  AssertTrue(n_dim <= kGemvN, 9, "n_dim exceeds expected buffer");
  const size_t len_b = k_dim * n_dim;
  // A allows -128 while B stays in [-127, 127] per kernel overflow precondition.
  for (size_t i = 0; i < k_dim; ++i)
    g_a[i] = PrngInt8(&seed, -128, 127);
  g_a[0] = -128;
  for (size_t i = 0; i < len_b; ++i)
    g_b[i] = PrngInt8(&seed, -127, 127);
  for (size_t i = 0; i < n_dim; ++i)
    g_c[i] = 0;
  g_c[n_dim] = kI32Canary;

  int32_t expected[kGemvN];
  ScalarInt8Matmul(g_a, g_b, expected, /*m_dim=*/1, k_dim, n_dim);

  const int8_t *cap_a = MakeRoCap(g_a, k_dim);
  const int8_t *cap_b = MakeRoCap(g_b, len_b);
  int32_t *cap_c      = MakeRwCap(g_c, n_dim);

  rvv_gemv_int8(cap_a, cap_b, cap_c, k_dim, n_dim);

  AssertExactI32(g_c, expected, n_dim, fail_code, "rvv_gemv_int8 exact mismatch");
  AssertTrue(g_c[n_dim] == kI32Canary, fail_code + 1, "rvv_gemv_int8 corrupted trailing canary");
  UartPuts("PASS ");
  UartPuts(label);
  UartPuts("\n");
}

// Verifies rvv_matmul_int8 (including misaligned row A + 5) against ScalarInt8Matmul.
void CheckMatmul() {
  constexpr size_t kLenA = kMatmulM * kMatmulK;
  constexpr size_t kLenB = kMatmulK * kMatmulN;
  constexpr size_t kLenC = kMatmulM * kMatmulN;

  uint32_t seed = 0x76543210U;
  for (size_t i = 0; i < kLenA; ++i)
    g_a[i] = PrngInt8(&seed, -128, 127);
  for (size_t i = 0; i < kLenB; ++i)
    g_b[i] = PrngInt8(&seed, -127, 127);
  for (size_t i = 0; i < kLenC; ++i)
    g_c[i] = 0;
  g_c[kLenC] = kI32Canary;

  int32_t expected[kLenC];
  ScalarInt8Matmul(g_a, g_b, expected, kMatmulM, kMatmulK, kMatmulN);

  const int8_t *cap_a = MakeRoCap(g_a, kLenA);
  const int8_t *cap_b = MakeRoCap(g_b, kLenB);
  int32_t *cap_c      = MakeRwCap(g_c, kLenC);

  rvv_matmul_int8(cap_a, cap_b, cap_c, kMatmulM, kMatmulK, kMatmulN);

  AssertExactI32(g_c, expected, kLenC, 14, "rvv_matmul_int8 exact mismatch");
  AssertTrue(g_c[kLenC] == kI32Canary, 15, "rvv_matmul_int8 corrupted trailing canary");
  UartPuts("PASS positive_matmul (M=3, K=5, N=130)\n");
}

// Verifies five CHERI bounds and permission traps on rvv_gemv_int8.
void CheckNegativeTraps() {
  constexpr size_t kLenB = kGemvK * kGemvN;
  const int8_t *cap_a    = MakeRoCap(g_a, kGemvK);
  const int8_t *cap_b    = MakeRoCap(g_b, kLenB);
  int32_t *cap_c         = MakeRwCap(g_c, kGemvN);

  // 1. Scalar OOB load on A (4 B, exact E = 0; faults in K-tail at k = 4).
  const int8_t *short_a = MakeRoCap(g_a, kGemvK - 1);
  ExpectCheriTrap("oob_load_a", 20, kCapExBounds,
                  [&]() { rvv_gemv_int8(short_a, cap_b, cap_c, kGemvK, kGemvN); });

  // 2. Inline-asm vle8.v OOB load on B (1136 B = -4 B, exact E = 2).
  const int8_t *short_b = MakeRoCap(g_b, kLenB - 4);
  ExpectCheriTrap("oob_load_b", 30, kCapExBounds,
                  [&]() { rvv_gemv_int8(cap_a, short_b, cap_c, kGemvK, kGemvN); });

  // 3. N-tail vse32.v OOB store on C (227 i32 = 908 B, exact E = 1) + canary.
  g_c[kGemvN - 1]  = kI32Canary;
  int32_t *short_c = MakeRwCap(g_c, kGemvN - 1);
  ExpectCheriTrap("oob_store_c", 40, kCapExBounds,
                  [&]() { rvv_gemv_int8(cap_a, cap_b, short_c, kGemvK, kGemvN); });
  AssertTrue(g_c[kGemvN - 1] == kI32Canary, 45,
             "int8_matmul OOB store corrupted canary past capability bound");

  // 4. Read-only store trap on C + canary.
  g_c[0]        = kI32Canary;
  int32_t *ro_c = const_cast<int32_t *>(MakeRoCap(g_c, kGemvN));
  ExpectCheriTrap("ro_store_c", 50, kCapExPermitStore,
                  [&]() { rvv_gemv_int8(cap_a, cap_b, ro_c, kGemvK, kGemvN); });
  AssertTrue(g_c[0] == kI32Canary, 55, "int8_matmul RO store modified read-only destination");

  // 5. Write-only load trap on inline-asm vle8.v over B.
  const int8_t *wo_b = MakeWoCap(g_b, kLenB);
  ExpectCheriTrap("wo_load_b", 60, kCapExPermitLoad,
                  [&]() { rvv_gemv_int8(cap_a, wo_b, cap_c, kGemvK, kGemvN); });
}

}  // namespace

namespace cheriot_tests {

// Runs all INT8 matmul positive and negative CHERI tests.
void RunInt8MatmulTests() {
  CheckGemv(kGemvK, kGemvN, 0x11223344U, 10, "positive_gemv (K=5, N=228)");
  CheckGemv(kTailK, kTailN, 0x55667788U, 12, "positive_gemv_tail (K=5, N=37)");
  CheckMatmul();
  CheckNegativeTraps();
  CheckGemv(kGemvK, kGemvN, 0x11223344U, 70, "positive_gemv_rerun");
  CheckMatmul();
}

}  // namespace cheriot_tests

#ifndef CHERIOT_NO_MAIN
extern "C" int main() {
  cheriot_harness::RunStandaloneSuite("int8_matmul", cheriot_tests::RunInt8MatmulTests);
}
#endif

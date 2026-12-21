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

extern "C" void rvv_residual_add_bf16(const __bf16 *__restrict__ A, const __bf16 *__restrict__ B,
                                      __bf16 *__restrict__ Y, size_t total_elements);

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
using ::cheriot_harness::kCapExTag;
using ::cheriot_harness::MakeRoCap;
using ::cheriot_harness::MakeRwCap;
using ::cheriot_harness::MakeWoCap;
using ::cheriot_harness::PrngBf16;
using ::cheriot_harness::UartPuts;

// N = 131 BF16 elements (262 B, exact E = 0) exercises both the 2 * VLMAX fast
// path and the tail loop at VLEN = 256 (VLMAX = 64) and VLEN = 128 (VLMAX = 32).
constexpr size_t kMainElements = 131;
constexpr size_t kRoElements   = 17;

alignas(64) uint16_t g_a[kMainElements];
alignas(64) uint16_t g_b[kMainElements];
// Extra trailing slot holds a 16-bit canary for positive runs; g_y[130] serves
// as the canary during the 130-element (260 B) OOB-store negative test.
alignas(64) uint16_t g_y[kMainElements + 1];
alignas(64) uint16_t g_expected[kMainElements];

// Placed in pcc-relative .rodata (inside .text) to verify execute-permission
// stripping on read-only constant BF16 inputs.
alignas(64) const uint16_t g_ro_a[kRoElements] = {
    0xc108U, 0xc0e8U, 0xc0c0U, 0xc098U, 0xc060U, 0xc010U, 0xbf80U, 0xbf00U, 0x0000U,
    0x3f00U, 0x3fa0U, 0x4020U, 0x4070U, 0x40a0U, 0x40c8U, 0x40f0U, 0x410cU};
alignas(64) const uint16_t g_ro_b[kRoElements] = {
    0x3e80U, 0x3fc0U, 0xc030U, 0x4080U, 0xc0a8U, 0x40d0U, 0xc0f8U, 0x4110U, 0xbe00U,
    0x3f90U, 0xc020U, 0x4050U, 0xc090U, 0x40b8U, 0xc0c0U, 0x40e8U, 0xc108U};

// Verifies rvv_residual_add_bf16 bit-exact against software RNE FP32 add.
void CheckPositivePrng() {
  uint32_t seed = 0x13579bdfU;
  for (size_t i = 0; i < kMainElements; ++i) {
    g_a[i]        = PrngBf16(&seed, 512.0f);
    g_b[i]        = PrngBf16(&seed, 512.0f);
    g_y[i]        = 0U;
    g_expected[i] = FloatToBf16Rne(Bf16ToFloat(g_a[i]) + Bf16ToFloat(g_b[i]));
  }
  g_y[kMainElements] = kCanaryBf16Bits;

  const uint16_t *cap_a = MakeRoCap(g_a, kMainElements);
  const uint16_t *cap_b = MakeRoCap(g_b, kMainElements);
  uint16_t *cap_y       = MakeRwCap(g_y, kMainElements);

  rvv_residual_add_bf16(AsBf16(cap_a), AsBf16(cap_b), AsBf16(cap_y), kMainElements);

  AssertExactBf16(g_y, g_expected, kMainElements, 10, "PRNG positive bf16 residual_add mismatch");
  AssertTrue(g_y[kMainElements] == kCanaryBf16Bits, 11,
             "PRNG positive run corrupted trailing canary");
  UartPuts("PASS positive_prng (N=131)\n");
}

// Verifies .rodata pcc execute-stripping and exact 2-byte bounds on N = 17.
void CheckPositiveRodata() {
  AssertTrue((__builtin_cheri_perms_get(g_ro_a) & __CHERIOT_PERMISSION_EXECUTE__) != 0, 12,
             "expected .rodata pointer to originate from pcc");

  const uint16_t *cap_a = MakeRoCap(g_ro_a, kRoElements);
  const uint16_t *cap_b = MakeRoCap(g_ro_b, kRoElements);
  AssertTrue((__builtin_cheri_perms_get(cap_a) & __CHERIOT_PERMISSION_EXECUTE__) == 0, 13,
             "MakeRoCap failed to strip Execute permission from .rodata");

  for (size_t i = 0; i < kRoElements; ++i) {
    g_y[i]        = 0U;
    g_expected[i] = FloatToBf16Rne(Bf16ToFloat(g_ro_a[i]) + Bf16ToFloat(g_ro_b[i]));
  }
  g_y[kRoElements] = kCanaryBf16Bits;
  uint16_t *cap_y  = MakeRwCap(g_y, kRoElements);

  rvv_residual_add_bf16(AsBf16(cap_a), AsBf16(cap_b), AsBf16(cap_y), kRoElements);

  AssertExactBf16(g_y, g_expected, kRoElements, 14, "rodata positive bf16 residual_add mismatch");
  AssertTrue(g_y[kRoElements] == kCanaryBf16Bits, 15,
             "rodata positive run corrupted trailing canary");
  UartPuts("PASS positive_rodata (N=17)\n");
}

// Verifies five exact 2-byte CHERI bounds, permission, and tag traps.
void CheckNegativeTraps() {
  const uint16_t *full_a = MakeRoCap(g_a, kMainElements);
  const uint16_t *full_b = MakeRoCap(g_b, kMainElements);
  uint16_t *full_y       = MakeRwCap(g_y, kMainElements);

  // 1. Out-of-bounds vector load (in1 bounded to 130 BF16 = 260 B, N = 131).
  const uint16_t *short_a = MakeRoCap(g_a, kMainElements - 1);
  ExpectCheriTrap("oob_load", 20, kCapExBounds, [&]() {
    rvv_residual_add_bf16(AsBf16(short_a), AsBf16(full_b), AsBf16(full_y), kMainElements);
  });

  // 2. Out-of-bounds vector store (out bounded to 130 BF16) + 16-bit canary.
  g_y[kMainElements - 1] = kCanaryBf16Bits;
  uint16_t *short_y      = MakeRwCap(g_y, kMainElements - 1);
  ExpectCheriTrap("oob_store", 30, kCapExBounds, [&]() {
    rvv_residual_add_bf16(AsBf16(full_a), AsBf16(full_b), AsBf16(short_y), kMainElements);
  });
  AssertTrue(g_y[kMainElements - 1] == kCanaryBf16Bits, 35,
             "OOB vector store modified canary past capability bound");

  // 3. Read-only vector store (out lacks PermitStore).
  g_y[0]         = kCanaryBf16Bits;
  uint16_t *ro_y = const_cast<uint16_t *>(MakeRoCap(g_y, kMainElements));
  ExpectCheriTrap("ro_store", 40, kCapExPermitStore, [&]() {
    rvv_residual_add_bf16(AsBf16(full_a), AsBf16(full_b), AsBf16(ro_y), kMainElements);
  });
  AssertTrue(g_y[0] == kCanaryBf16Bits, 45, "RO vector store modified read-only destination");

  // 4. Write-only vector load (in1 lacks PermitLoad).
  const uint16_t *wo_a = MakeWoCap(g_a, kMainElements);
  ExpectCheriTrap("wo_load", 50, kCapExPermitLoad, [&]() {
    rvv_residual_add_bf16(AsBf16(wo_a), AsBf16(full_b), AsBf16(full_y), kMainElements);
  });

  // 5. Untagged capability load.
  const uint16_t *untagged_a = __builtin_cheri_tag_clear(full_a);
  ExpectCheriTrap("untagged_cap", 60, kCapExTag, [&]() {
    rvv_residual_add_bf16(AsBf16(untagged_a), AsBf16(full_b), AsBf16(full_y), kMainElements);
  });
}

}  // namespace

namespace cheriot_tests {

// Runs all BF16 residual_add positive and negative CHERI tests.
void RunBf16ResidualAddTests() {
  CheckBf16HelpersSelfTest(8);
  UartPuts("PASS bf16_helpers_self_check\n");
  CheckPositivePrng();
  CheckPositiveRodata();
  CheckNegativeTraps();
  CheckPositivePrng();
}

}  // namespace cheriot_tests

#ifndef CHERIOT_NO_MAIN
extern "C" int main() {
  cheriot_harness::RunStandaloneSuite("bf16_residual_add", cheriot_tests::RunBf16ResidualAddTests);
}
#endif

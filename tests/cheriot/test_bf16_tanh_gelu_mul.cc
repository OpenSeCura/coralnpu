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

extern "C" void rvv_tanh_gelu_mul_bf16(const __bf16 *__restrict__ gate,
                                       const __bf16 *__restrict__ up, __bf16 *__restrict__ output,
                                       size_t total_elements);

namespace {

using ::cheriot_harness::AsBf16;
using ::cheriot_harness::AssertAllCloseBf16;
using ::cheriot_harness::AssertTrue;
using ::cheriot_harness::Bf16ToFloat;
using ::cheriot_harness::CheckBf16HelpersSelfTest;
using ::cheriot_harness::CheckScalarExpfSelfTest;
using ::cheriot_harness::ExpectCheriTrap;
using ::cheriot_harness::FloatToBf16Rne;
using ::cheriot_harness::kCanaryBf16Bits;
using ::cheriot_harness::kCapExBounds;
using ::cheriot_harness::kCapExPermitStore;
using ::cheriot_harness::MakeRoCap;
using ::cheriot_harness::MakeRwCap;
using ::cheriot_harness::PrngBf16;
using ::cheriot_harness::ScalarTanhf;
using ::cheriot_harness::UartPuts;

// N = 131 BF16 elements (262 B, exact E = 0) hits both bulk VLMAX chunks and
// tail iterations at VLEN = 256 (VLMAX = 64) and VLEN = 128 (VLMAX = 32).
constexpr size_t kElements = 131;
// Padé tanh approximation peaks at 0.0217 near x = +/-1.95 plus BF16 rounding.
constexpr float kAtol = 3.5e-2f;
constexpr float kRtol = 2e-2f;

alignas(64) uint16_t g_gate[kElements];
alignas(64) uint16_t g_up[kElements];
alignas(64) uint16_t g_out[kElements + 1];
alignas(64) uint16_t g_expected[kElements];

// Computes scalar FP32 tanh-GELU-multiply reference with BF16 I/O.
void ScalarTanhGeluMulBf16(const uint16_t *gate, const uint16_t *up, uint16_t *out, size_t n) {
  constexpr float kCa = 0.79788456f;
  constexpr float kCb = 0.035677408f;
  for (size_t i = 0; i < n; ++i) {
    const float x = Bf16ToFloat(gate[i]);
    const float u = Bf16ToFloat(up[i]);
    const float z = x * (kCa + kCb * x * x);
    out[i]        = FloatToBf16Rne(0.5f * x * u * (1.0f + ScalarTanhf(z)));
  }
}

// Verifies rvv_tanh_gelu_mul_bf16 on exact-bounded buffers over gate in [-4, 4].
void CheckPositive() {
  uint32_t seed                         = 0x517cc1b7U;
  static constexpr float kAnchorGates[] = {-4.0f, -3.5f, -1.95f, 0.0f, 1.95f, 3.5f, 4.0f};
  for (size_t i = 0; i < kElements; ++i) {
    g_gate[i] = (i < 7) ? FloatToBf16Rne(kAnchorGates[i]) : PrngBf16(&seed, 4.0f);
    g_up[i]   = PrngBf16(&seed, 1.0f);
    g_out[i]  = 0U;
  }
  g_out[kElements] = kCanaryBf16Bits;

  ScalarTanhGeluMulBf16(g_gate, g_up, g_expected, kElements);

  const uint16_t *cap_gate = MakeRoCap(g_gate, kElements);
  const uint16_t *cap_up   = MakeRoCap(g_up, kElements);
  uint16_t *cap_out        = MakeRwCap(g_out, kElements);

  rvv_tanh_gelu_mul_bf16(AsBf16(cap_gate), AsBf16(cap_up), AsBf16(cap_out), kElements);

  AssertAllCloseBf16(g_out, g_expected, kElements, kAtol, kRtol, 12,
                     "tanh_gelu_mul_bf16 numerical mismatch");
  AssertTrue(g_out[kElements] == kCanaryBf16Bits, 13,
             "tanh_gelu_mul_bf16 corrupted trailing canary");
  UartPuts("PASS positive_tanh_gelu_mul (N=131)\n");
}

// Verifies three exact 2-byte CHERI bounds and permission traps.
void CheckNegativeTraps() {
  const uint16_t *cap_gate = MakeRoCap(g_gate, kElements);
  const uint16_t *cap_up   = MakeRoCap(g_up, kElements);
  uint16_t *cap_out        = MakeRwCap(g_out, kElements);

  // 1. OOB load on gate (130 BF16 = 260 B, exact E = 0).
  const uint16_t *short_gate = MakeRoCap(g_gate, kElements - 1);
  ExpectCheriTrap("oob_load_gate", 20, kCapExBounds, [&]() {
    rvv_tanh_gelu_mul_bf16(AsBf16(short_gate), AsBf16(cap_up), AsBf16(cap_out), kElements);
  });

  // 2. OOB store on output + 16-bit canary check.
  g_out[kElements - 1] = kCanaryBf16Bits;
  uint16_t *short_out  = MakeRwCap(g_out, kElements - 1);
  ExpectCheriTrap("oob_store_out", 30, kCapExBounds, [&]() {
    rvv_tanh_gelu_mul_bf16(AsBf16(cap_gate), AsBf16(cap_up), AsBf16(short_out), kElements);
  });
  AssertTrue(g_out[kElements - 1] == kCanaryBf16Bits, 35,
             "tanh_gelu_mul_bf16 OOB store corrupted canary past capability bound");

  // 3. Read-only destination trap + canary check.
  g_out[0]         = kCanaryBf16Bits;
  uint16_t *ro_out = const_cast<uint16_t *>(MakeRoCap(g_out, kElements));
  ExpectCheriTrap("ro_store_out", 40, kCapExPermitStore, [&]() {
    rvv_tanh_gelu_mul_bf16(AsBf16(cap_gate), AsBf16(cap_up), AsBf16(ro_out), kElements);
  });
  AssertTrue(g_out[0] == kCanaryBf16Bits, 45,
             "tanh_gelu_mul_bf16 RO store modified read-only destination");
}

}  // namespace

namespace cheriot_tests {

// Runs all BF16 tanh_gelu_mul positive and negative CHERI tests.
void RunBf16TanhGeluMulTests() {
  CheckBf16HelpersSelfTest(8);
  UartPuts("PASS bf16_helpers_self_check\n");
  CheckScalarExpfSelfTest(10);
  UartPuts("PASS scalar_expf_self_check\n");
  CheckPositive();
  CheckNegativeTraps();
  CheckPositive();
}

}  // namespace cheriot_tests

#ifndef CHERIOT_NO_MAIN
extern "C" int main() {
  cheriot_harness::RunStandaloneSuite("bf16_tanh_gelu_mul", cheriot_tests::RunBf16TanhGeluMulTests);
}
#endif

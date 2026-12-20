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

extern "C" void rvv_tanh_gelu_mul_f32(const float *__restrict__ gate, const float *__restrict__ up,
                                      float *__restrict__ output, size_t total_elements);

namespace {

using ::cheriot_harness::AssertAllClose;
using ::cheriot_harness::AssertTrue;
using ::cheriot_harness::BitsToFloat;
using ::cheriot_harness::CheckScalarExpfSelfTest;
using ::cheriot_harness::ExpectCheriTrap;
using ::cheriot_harness::FloatToBits;
using ::cheriot_harness::kCanaryBits;
using ::cheriot_harness::kCapExBounds;
using ::cheriot_harness::kCapExPermitStore;
using ::cheriot_harness::MakeRoCap;
using ::cheriot_harness::MakeRwCap;
using ::cheriot_harness::PrngFloat;
using ::cheriot_harness::ScalarTanhf;
using ::cheriot_harness::UartPuts;

// N = 131 floats (524 B, exact E = 1) hits both bulk VLMAX chunks and tail
// iterations at VLEN = 256 (VLMAX = 64) and VLEN = 128 (VLMAX = 32), plus
// VLA csp vector register spills (vs8r.v).
constexpr size_t kElements = 131;
// Padé tanh approximation error peaks at 0.0217 near x = +/-1.95 over [-4, 4].
constexpr float kAtol = 2.5e-2f;
constexpr float kRtol = 1e-2f;

alignas(64) float g_gate[kElements];
alignas(64) float g_up[kElements];
alignas(64) float g_out[kElements + 1];
alignas(64) float g_expected[kElements];

// Computes scalar FP32 tanh-GELU-multiply reference using ScalarTanhf.
void ScalarTanhGeluMul(const float *gate, const float *up, float *out, size_t n) {
  constexpr float kCa = 0.79788456f;
  constexpr float kCb = 0.035677408f;
  for (size_t i = 0; i < n; ++i) {
    const float x = gate[i];
    const float z = x * (kCa + kCb * x * x);
    out[i]        = 0.5f * x * up[i] * (1.0f + ScalarTanhf(z));
  }
}

// Verifies rvv_tanh_gelu_mul_f32 on exact-bounded buffers over gate in [-4, 4].
void CheckPositive() {
  uint32_t seed = 0x517cc1b7U;
  // Pin key clamp and peak-curvature values deterministically alongside PRNG.
  static constexpr float kAnchorGates[] = {-4.0f, -3.5f, -1.95f, 0.0f, 1.95f, 3.5f, 4.0f};
  for (size_t i = 0; i < kElements; ++i) {
    g_gate[i] = (i < 7) ? kAnchorGates[i] : PrngFloat(&seed, 4.0f);
    g_up[i]   = PrngFloat(&seed, 1.0f);
    g_out[i]  = 0.0f;
  }
  g_out[kElements] = BitsToFloat(kCanaryBits);

  ScalarTanhGeluMul(g_gate, g_up, g_expected, kElements);

  const float *cap_gate = MakeRoCap(g_gate, kElements);
  const float *cap_up   = MakeRoCap(g_up, kElements);
  float *cap_out        = MakeRwCap(g_out, kElements);

  rvv_tanh_gelu_mul_f32(cap_gate, cap_up, cap_out, kElements);

  AssertAllClose(g_out, g_expected, kElements, kAtol, kRtol, 12,
                 "tanh_gelu_mul_f32 numerical mismatch");
  AssertTrue(FloatToBits(g_out[kElements]) == kCanaryBits, 13,
             "tanh_gelu_mul_f32 corrupted trailing canary");
  UartPuts("PASS positive_tanh_gelu_mul (N=131)\n");
}

// Verifies three CHERI bounds and permission traps on rvv_tanh_gelu_mul_f32.
void CheckNegativeTraps() {
  const float *cap_gate = MakeRoCap(g_gate, kElements);
  const float *cap_up   = MakeRoCap(g_up, kElements);
  float *cap_out        = MakeRwCap(g_out, kElements);

  // 1. OOB load on gate (130 floats = 520 B, exact E = 1).
  const float *short_gate = MakeRoCap(g_gate, kElements - 1);
  ExpectCheriTrap("oob_load_gate", 20, kCapExBounds,
                  [&]() { rvv_tanh_gelu_mul_f32(short_gate, cap_up, cap_out, kElements); });

  // 2. OOB store on output + canary check.
  g_out[kElements - 1] = BitsToFloat(kCanaryBits);
  float *short_out     = MakeRwCap(g_out, kElements - 1);
  ExpectCheriTrap("oob_store_out", 30, kCapExBounds,
                  [&]() { rvv_tanh_gelu_mul_f32(cap_gate, cap_up, short_out, kElements); });
  AssertTrue(FloatToBits(g_out[kElements - 1]) == kCanaryBits, 35,
             "tanh_gelu_mul OOB store corrupted canary past capability bound");

  // 3. Read-only destination trap + canary check.
  g_out[0]      = BitsToFloat(kCanaryBits);
  float *ro_out = const_cast<float *>(MakeRoCap(g_out, kElements));
  ExpectCheriTrap("ro_store_out", 40, kCapExPermitStore,
                  [&]() { rvv_tanh_gelu_mul_f32(cap_gate, cap_up, ro_out, kElements); });
  AssertTrue(FloatToBits(g_out[0]) == kCanaryBits, 45,
             "tanh_gelu_mul RO store modified read-only destination");
}

}  // namespace

namespace cheriot_tests {

// Runs all FP32 tanh_gelu_mul positive and negative CHERI tests.
void RunTanhGeluMulTests() {
  CheckScalarExpfSelfTest(10);
  UartPuts("PASS scalar_expf_self_check\n");
  CheckPositive();
  CheckNegativeTraps();
  CheckPositive();
}

}  // namespace cheriot_tests

#ifndef CHERIOT_NO_MAIN
extern "C" int main() {
  cheriot_harness::RunStandaloneSuite("tanh_gelu_mul", cheriot_tests::RunTanhGeluMulTests);
}
#endif

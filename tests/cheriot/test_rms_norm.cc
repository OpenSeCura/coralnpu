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

extern "C" void RmsNormF(size_t seq_len, size_t hidden_size, float epsilon,
                         const float *__restrict__ input, const float *__restrict__ weight,
                         float *__restrict__ output);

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

constexpr size_t kMainSeq    = 3;
constexpr size_t kMainHidden = 67;  // in/out = 804 B (E=1), w = 268 B (E=0).
constexpr size_t kTailSeq    = 2;
constexpr size_t kTailHidden = 17;  // H < VLMAX at both VLEN=256 and 128.
constexpr float kEpsilon     = 1e-6f;
constexpr float kTol         = 1e-6f;

constexpr size_t kMaxElems = kMainSeq * kMainHidden;

alignas(64) float g_in[kMaxElems];
alignas(64) float g_w[kMainHidden];
alignas(64) float g_out[kMaxElems + 1];
alignas(64) float g_expected[kMaxElems];

// Computes scalar FP32 Gemma RMSNorm with (1 + weight) scaling.
void ScalarRmsNorm(size_t seq_len, size_t hidden_size, float epsilon, const float *input,
                   const float *weight, float *output) {
  for (size_t s = 0; s < seq_len; ++s) {
    const float *x = input + s * hidden_size;
    float *y       = output + s * hidden_size;
    float sum_sq   = 0.0f;
    for (size_t h = 0; h < hidden_size; ++h) {
      sum_sq += x[h] * x[h];
    }
    const float inv_rms =
        1.0f / __builtin_sqrtf(sum_sq / static_cast<float>(hidden_size) + epsilon);
    for (size_t h = 0; h < hidden_size; ++h) {
      // Gemma RMSNorm applies (1 + weight) scaling.
      y[h] = x[h] * inv_rms * (1.0f + weight[h]);
    }
  }
}

// Verifies RmsNormF on exact-bounded buffers against ScalarRmsNorm.
void CheckPositive(size_t seq_len, size_t hidden_size, uint32_t seed, uint32_t fail_code,
                   const char *label) {
  const size_t total = seq_len * hidden_size;
  for (size_t i = 0; i < total; ++i)
    g_in[i] = PrngFloat(&seed, 1.0f);
  for (size_t h = 0; h < hidden_size; ++h)
    g_w[h] = PrngFloat(&seed, 0.5f);
  for (size_t i = 0; i < total; ++i)
    g_out[i] = 0.0f;
  g_out[total] = BitsToFloat(kCanaryBits);

  ScalarRmsNorm(seq_len, hidden_size, kEpsilon, g_in, g_w, g_expected);

  const float *cap_in = MakeRoCap(g_in, total);
  const float *cap_w  = MakeRoCap(g_w, hidden_size);
  float *cap_out      = MakeRwCap(g_out, total);

  RmsNormF(seq_len, hidden_size, kEpsilon, cap_in, cap_w, cap_out);

  AssertAllClose(g_out, g_expected, total, kTol, kTol, fail_code, "RmsNormF numerical mismatch");
  AssertTrue(FloatToBits(g_out[total]) == kCanaryBits, fail_code + 1,
             "RmsNormF corrupted trailing canary");
  UartPuts("PASS ");
  UartPuts(label);
  UartPuts("\n");
}

// Verifies Pass 1/Pass 2 CHERI bounds and permission traps on RmsNormF.
void CheckNegativeTraps() {
  constexpr size_t kTotal = kMainSeq * kMainHidden;
  const float *cap_in     = MakeRoCap(g_in, kTotal);
  const float *cap_w      = MakeRoCap(g_w, kMainHidden);
  float *cap_out          = MakeRwCap(g_out, kTotal);

  // 1. Pass 1 OOB load on input (200 floats = 800 B, exact E = 1).
  const float *short_in = MakeRoCap(g_in, kTotal - 1);
  ExpectCheriTrap("oob_load_in", 20, kCapExBounds,
                  [&]() { RmsNormF(kMainSeq, kMainHidden, kEpsilon, short_in, cap_w, cap_out); });

  // 2. Pass 2 OOB load on weight (66 floats = 264 B, exact E = 0).
  const float *short_w = MakeRoCap(g_w, kMainHidden - 1);
  ExpectCheriTrap("oob_load_w", 30, kCapExBounds,
                  [&]() { RmsNormF(kMainSeq, kMainHidden, kEpsilon, cap_in, short_w, cap_out); });

  // 3. Pass 2 OOB store on output + canary check.
  g_out[kTotal - 1] = BitsToFloat(kCanaryBits);
  float *short_out  = MakeRwCap(g_out, kTotal - 1);
  ExpectCheriTrap("oob_store_out", 40, kCapExBounds,
                  [&]() { RmsNormF(kMainSeq, kMainHidden, kEpsilon, cap_in, cap_w, short_out); });
  AssertTrue(FloatToBits(g_out[kTotal - 1]) == kCanaryBits, 45,
             "RmsNormF OOB store corrupted canary past capability bound");

  // 4. Read-only destination trap.
  g_out[0]      = BitsToFloat(kCanaryBits);
  float *ro_out = const_cast<float *>(MakeRoCap(g_out, kTotal));
  ExpectCheriTrap("ro_store_out", 50, kCapExPermitStore,
                  [&]() { RmsNormF(kMainSeq, kMainHidden, kEpsilon, cap_in, cap_w, ro_out); });
  AssertTrue(FloatToBits(g_out[0]) == kCanaryBits, 55,
             "RmsNormF RO store modified read-only destination");
}

}  // namespace

namespace cheriot_tests {

// Runs all FP32 RMSNorm positive and negative CHERI tests.
void RunRmsNormTests() {
  CheckPositive(kMainSeq, kMainHidden, 0x31415926U, 10, "positive_main (seq=3, H=67)");
  CheckPositive(kTailSeq, kTailHidden, 0x27182818U, 12, "positive_tail (seq=2, H=17)");
  CheckNegativeTraps();
  CheckPositive(kMainSeq, kMainHidden, 0x31415926U, 14, "positive_main_rerun (seq=3, H=67)");
}

}  // namespace cheriot_tests

#ifndef CHERIOT_NO_MAIN
extern "C" int main() {
  cheriot_harness::RunStandaloneSuite("rms_norm", cheriot_tests::RunRmsNormTests);
}
#endif

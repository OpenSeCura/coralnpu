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

extern "C" void RmsNormBf16(size_t seq_len, size_t hidden_size, float epsilon,
                            const __bf16 *__restrict__ input, const __bf16 *__restrict__ weight,
                            __bf16 *__restrict__ output);

namespace {

using ::cheriot_harness::AsBf16;
using ::cheriot_harness::AssertAllCloseBf16;
using ::cheriot_harness::AssertTrue;
using ::cheriot_harness::Bf16ToFloat;
using ::cheriot_harness::CheckBf16HelpersSelfTest;
using ::cheriot_harness::ExpectCheriTrap;
using ::cheriot_harness::FloatToBf16Rne;
using ::cheriot_harness::kCanaryBf16Bits;
using ::cheriot_harness::kCapExBounds;
using ::cheriot_harness::kCapExPermitStore;
using ::cheriot_harness::MakeRoCap;
using ::cheriot_harness::MakeRwCap;
using ::cheriot_harness::PrngBf16;
using ::cheriot_harness::UartPuts;

constexpr size_t kMainSeq    = 3;
constexpr size_t kMainHidden = 67;  // in/out = 402 B (E=0), w = 134 B (E=0).
constexpr size_t kTailSeq    = 2;
constexpr size_t kTailHidden = 17;  // H < VLMAX at both VLEN=256 and 128.
constexpr float kEpsilon     = 1e-6f;
// BF16 has 7 mantissa bits (~7.8e-3 ULP); allow ~2 ULPs across reduction order.
constexpr float kTol = 2e-2f;

constexpr size_t kMaxElems = kMainSeq * kMainHidden;

alignas(64) uint16_t g_in[kMaxElems];
alignas(64) uint16_t g_w[kMainHidden];
alignas(64) uint16_t g_out[kMaxElems + 1];
alignas(64) uint16_t g_expected[kMaxElems];

// Computes scalar FP32 Gemma RMSNorm with BF16 I/O and (1 + weight) scaling.
void ScalarRmsNormBf16(size_t seq_len, size_t hidden_size, float epsilon, const uint16_t *input,
                       const uint16_t *weight, uint16_t *output) {
  for (size_t s = 0; s < seq_len; ++s) {
    const uint16_t *x = input + s * hidden_size;
    uint16_t *y       = output + s * hidden_size;
    float sum_sq      = 0.0f;
    for (size_t h = 0; h < hidden_size; ++h) {
      const float xh = Bf16ToFloat(x[h]);
      sum_sq += xh * xh;
    }
    const float inv_rms =
        1.0f / __builtin_sqrtf(sum_sq / static_cast<float>(hidden_size) + epsilon);
    for (size_t h = 0; h < hidden_size; ++h) {
      const float xh = Bf16ToFloat(x[h]);
      const float wh = Bf16ToFloat(weight[h]);
      y[h]           = FloatToBf16Rne(xh * inv_rms * (1.0f + wh));
    }
  }
}

// Verifies RmsNormBf16 on exact-bounded buffers against ScalarRmsNormBf16.
void CheckPositive(size_t seq_len, size_t hidden_size, uint32_t seed, uint32_t fail_code,
                   const char *label) {
  const size_t total = seq_len * hidden_size;
  for (size_t i = 0; i < total; ++i)
    g_in[i] = PrngBf16(&seed, 1.0f);
  for (size_t h = 0; h < hidden_size; ++h)
    g_w[h] = PrngBf16(&seed, 0.5f);
  for (size_t i = 0; i < total; ++i)
    g_out[i] = 0U;
  g_out[total] = kCanaryBf16Bits;

  ScalarRmsNormBf16(seq_len, hidden_size, kEpsilon, g_in, g_w, g_expected);

  const uint16_t *cap_in = MakeRoCap(g_in, total);
  const uint16_t *cap_w  = MakeRoCap(g_w, hidden_size);
  uint16_t *cap_out      = MakeRwCap(g_out, total);

  RmsNormBf16(seq_len, hidden_size, kEpsilon, AsBf16(cap_in), AsBf16(cap_w), AsBf16(cap_out));

  AssertAllCloseBf16(g_out, g_expected, total, kTol, kTol, fail_code,
                     "RmsNormBf16 numerical mismatch");
  AssertTrue(g_out[total] == kCanaryBf16Bits, fail_code + 1,
             "RmsNormBf16 corrupted trailing canary");
  UartPuts("PASS ");
  UartPuts(label);
  UartPuts("\n");
}

// Verifies four exact 2-byte Pass 1/Pass 2 CHERI bounds and permission traps.
void CheckNegativeTraps() {
  constexpr size_t kTotal = kMainSeq * kMainHidden;
  const uint16_t *cap_in  = MakeRoCap(g_in, kTotal);
  const uint16_t *cap_w   = MakeRoCap(g_w, kMainHidden);
  uint16_t *cap_out       = MakeRwCap(g_out, kTotal);

  // 1. Pass 1 OOB load on input (200 BF16 = 400 B, exact E = 0).
  const uint16_t *short_in = MakeRoCap(g_in, kTotal - 1);
  ExpectCheriTrap("oob_load_in", 20, kCapExBounds, [&]() {
    RmsNormBf16(kMainSeq, kMainHidden, kEpsilon, AsBf16(short_in), AsBf16(cap_w), AsBf16(cap_out));
  });

  // 2. Pass 2 OOB load on weight (66 BF16 = 132 B, exact E = 0).
  const uint16_t *short_w = MakeRoCap(g_w, kMainHidden - 1);
  ExpectCheriTrap("oob_load_w", 30, kCapExBounds, [&]() {
    RmsNormBf16(kMainSeq, kMainHidden, kEpsilon, AsBf16(cap_in), AsBf16(short_w), AsBf16(cap_out));
  });

  // 3. Pass 2 OOB store on output + 16-bit canary check.
  g_out[kTotal - 1]   = kCanaryBf16Bits;
  uint16_t *short_out = MakeRwCap(g_out, kTotal - 1);
  ExpectCheriTrap("oob_store_out", 40, kCapExBounds, [&]() {
    RmsNormBf16(kMainSeq, kMainHidden, kEpsilon, AsBf16(cap_in), AsBf16(cap_w), AsBf16(short_out));
  });
  AssertTrue(g_out[kTotal - 1] == kCanaryBf16Bits, 45,
             "RmsNormBf16 OOB store corrupted canary past capability bound");

  // 4. Read-only destination trap.
  g_out[0]         = kCanaryBf16Bits;
  uint16_t *ro_out = const_cast<uint16_t *>(MakeRoCap(g_out, kTotal));
  ExpectCheriTrap("ro_store_out", 50, kCapExPermitStore, [&]() {
    RmsNormBf16(kMainSeq, kMainHidden, kEpsilon, AsBf16(cap_in), AsBf16(cap_w), AsBf16(ro_out));
  });
  AssertTrue(g_out[0] == kCanaryBf16Bits, 55,
             "RmsNormBf16 RO store modified read-only destination");
}

}  // namespace

namespace cheriot_tests {

// Runs all BF16 RMSNorm positive and negative CHERI tests.
void RunBf16RmsNormTests() {
  CheckBf16HelpersSelfTest(8);
  UartPuts("PASS bf16_helpers_self_check\n");
  CheckPositive(kMainSeq, kMainHidden, 0x31415926U, 10, "positive_main (seq=3, H=67)");
  CheckPositive(kTailSeq, kTailHidden, 0x27182818U, 12, "positive_tail (seq=2, H=17)");
  CheckNegativeTraps();
  CheckPositive(kMainSeq, kMainHidden, 0x31415926U, 14, "positive_main_rerun (seq=3, H=67)");
}

}  // namespace cheriot_tests

#ifndef CHERIOT_NO_MAIN
extern "C" int main() {
  cheriot_harness::RunStandaloneSuite("bf16_rms_norm", cheriot_tests::RunBf16RmsNormTests);
}
#endif

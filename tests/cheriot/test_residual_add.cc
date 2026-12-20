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

extern "C" void rvv_residual_add_f32(const float *__restrict__ A, const float *__restrict__ B,
                                     float *__restrict__ Y, size_t total_elements);

namespace {

using ::cheriot_harness::AssertTrue;
using ::cheriot_harness::BitsToFloat;
using ::cheriot_harness::ExitTohost;
using ::cheriot_harness::Fail;
using ::cheriot_harness::FloatToBits;
using ::cheriot_harness::kCapExBounds;
using ::cheriot_harness::kCapExPermitLoad;
using ::cheriot_harness::kCapExPermitStore;
using ::cheriot_harness::kCapExTag;
using ::cheriot_harness::kMcauseCheri;
using ::cheriot_harness::MakeRoCap;
using ::cheriot_harness::MakeRwCap;
using ::cheriot_harness::MakeWoCap;
using ::cheriot_harness::ReadVlenb;
using ::cheriot_harness::ReadVstart;
using ::cheriot_harness::RunExpectingTrap;
using ::cheriot_harness::UartPutc;
using ::cheriot_harness::UartPutDec;
using ::cheriot_harness::UartPutHex32;
using ::cheriot_harness::UartPuts;

// N = 131 floats (524 bytes) exercises both the 2 * VLMAX fast path and the
// tail loop at VLEN = 256 (VLMAX = 64) and VLEN = 128 (VLMAX = 32), while
// fitting exact CHERIoT compressed bounds (exp = 1).
constexpr size_t kMainElements = 131;
constexpr size_t kRoElements   = 17;
constexpr uint32_t kCanaryBits = 0xdeadbeefU;

alignas(64) float g_a[kMainElements];
alignas(64) float g_b[kMainElements];
// One extra trailing slot for positive-run canary checking; g_y[130] serves as
// the canary during the 130-element OOB-store negative test.
alignas(64) float g_y[kMainElements + 1];

// Placed in pcc-relative .rodata (inside .text) to verify execute-permission
// stripping on read-only constant inputs.
alignas(64) const
    float g_ro_a[kRoElements] = {-8.5f, -7.25f, -6.0f, -4.75f, -3.5f, -2.25f, -1.0f, -0.5f, 0.0f,
                                 0.5f,  1.25f,  2.5f,  3.75f,  5.0f,  6.25f,  7.5f,  8.75f};
alignas(64) const
    float g_ro_b[kRoElements] = {0.25f,  1.5f,  -2.75f, 4.0f,  -5.25f, 6.5f,  -7.75f, 9.0f, -0.125f,
                                 1.125f, -2.5f, 3.25f,  -4.5f, 5.75f,  -6.0f, 7.25f,  -8.5f};

uint32_t NextPrng(uint32_t *state) {
  uint32_t x = *state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x;
  return x;
}

float PrngFloat(uint32_t *state) {
  const int32_t signed_val = static_cast<int32_t>(NextPrng(state) & 0x3fffU) - 8192;
  return static_cast<float>(signed_val) * 0.0625f;
}

void CheckPositivePrng() {
  uint32_t seed = 0x13579bdfU;
  for (size_t i = 0; i < kMainElements; ++i) {
    g_a[i] = PrngFloat(&seed);
    g_b[i] = PrngFloat(&seed);
    g_y[i] = 0.0f;
  }
  g_y[kMainElements] = BitsToFloat(kCanaryBits);

  const float *cap_a = MakeRoCap(g_a, kMainElements);
  const float *cap_b = MakeRoCap(g_b, kMainElements);
  float *cap_y       = MakeRwCap(g_y, kMainElements);

  rvv_residual_add_f32(cap_a, cap_b, cap_y, kMainElements);

  for (size_t i = 0; i < kMainElements; ++i) {
    const float expected = g_a[i] + g_b[i];
    if (FloatToBits(g_y[i]) != FloatToBits(expected)) {
      Fail(10, "PRNG positive residual_add mismatch");
    }
  }
  AssertTrue(FloatToBits(g_y[kMainElements]) == kCanaryBits, 11,
             "PRNG positive run corrupted trailing canary");
  UartPuts("PASS positive_prng (N=131)\n");
}

void CheckPositiveRodata() {
  // Raw pointer to .rodata inside .text must be pcc-derived (executable), and
  // MakeRoCap must strip Execute permission cleanly.
  AssertTrue((__builtin_cheri_perms_get(g_ro_a) & __CHERIOT_PERMISSION_EXECUTE__) != 0, 12,
             "expected .rodata pointer to originate from pcc");

  const float *cap_a = MakeRoCap(g_ro_a, kRoElements);
  const float *cap_b = MakeRoCap(g_ro_b, kRoElements);
  AssertTrue((__builtin_cheri_perms_get(cap_a) & __CHERIOT_PERMISSION_EXECUTE__) == 0, 13,
             "MakeRoCap failed to strip Execute permission from .rodata");

  for (size_t i = 0; i < kRoElements; ++i) {
    g_y[i] = 0.0f;
  }
  g_y[kRoElements] = BitsToFloat(kCanaryBits);
  float *cap_y     = MakeRwCap(g_y, kRoElements);

  rvv_residual_add_f32(cap_a, cap_b, cap_y, kRoElements);

  for (size_t i = 0; i < kRoElements; ++i) {
    const float expected = g_ro_a[i] + g_ro_b[i];
    if (FloatToBits(g_y[i]) != FloatToBits(expected)) {
      Fail(14, "rodata positive residual_add mismatch");
    }
  }
  AssertTrue(FloatToBits(g_y[kRoElements]) == kCanaryBits, 15,
             "rodata positive run corrupted trailing canary");
  UartPuts("PASS positive_rodata (N=17)\n");
}

template <typename Fn>
void ExpectCheriTrap(const char *name, uint32_t fail_code, uint32_t expected_cause, Fn &&fn) {
  TrapFrame frame    = {};
  const bool trapped = RunExpectingTrap(fn, &frame);
  AssertTrue(trapped && frame.trapped == 1, fail_code, "expected CHERI trap did not fire");
  AssertTrue(frame.mcause == kMcauseCheri, fail_code + 1, "unexpected mcause (expected 0x1c)");
  const uint32_t cause   = frame.mtval & 0x1fU;
  const uint32_t cap_idx = (frame.mtval >> 5) & 0x3fU;
  AssertTrue(cause == expected_cause, fail_code + 2, "unexpected CHERI cause in mtval");
  AssertTrue(ReadVstart() == 0, fail_code + 3, "vstart was not cleared to 0 on trap recovery");

  UartPuts("PASS trap_");
  UartPuts(name);
  UartPuts(" cause=");
  UartPutHex32(cause);
  UartPuts(" cap_idx=");
  UartPutDec(cap_idx);
  UartPuts(" mepcc=");
  UartPutHex32(frame.mepcc_addr);
  UartPutc('\n');
}

void CheckNegativeTraps() {
  const float *full_a = MakeRoCap(g_a, kMainElements);
  const float *full_b = MakeRoCap(g_b, kMainElements);
  float *full_y       = MakeRwCap(g_y, kMainElements);

  // 1. Out-of-bounds vector load (in1 bounded to 130 floats, N = 131).
  const float *short_a = MakeRoCap(g_a, kMainElements - 1);
  ExpectCheriTrap("oob_load", 20, kCapExBounds,
                  [&]() { rvv_residual_add_f32(short_a, full_b, full_y, kMainElements); });

  // 2. Out-of-bounds vector store (out bounded to 130 floats) + canary intact.
  g_y[kMainElements - 1] = BitsToFloat(kCanaryBits);
  float *short_y         = MakeRwCap(g_y, kMainElements - 1);
  ExpectCheriTrap("oob_store", 30, kCapExBounds,
                  [&]() { rvv_residual_add_f32(full_a, full_b, short_y, kMainElements); });
  AssertTrue(FloatToBits(g_y[kMainElements - 1]) == kCanaryBits, 35,
             "OOB vector store modified canary past capability bound");

  // 3. Read-only vector store (out lacks PermitStore; directly gates CL A1).
  g_y[0]      = BitsToFloat(kCanaryBits);
  float *ro_y = const_cast<float *>(MakeRoCap(g_y, kMainElements));
  ExpectCheriTrap("ro_store", 40, kCapExPermitStore,
                  [&]() { rvv_residual_add_f32(full_a, full_b, ro_y, kMainElements); });
  AssertTrue(FloatToBits(g_y[0]) == kCanaryBits, 45,
             "RO vector store modified read-only destination");

  // 4. Write-only vector load (in1 lacks PermitLoad).
  const float *wo_a = MakeWoCap(g_a, kMainElements);
  ExpectCheriTrap("wo_load", 50, kCapExPermitLoad,
                  [&]() { rvv_residual_add_f32(wo_a, full_b, full_y, kMainElements); });

  // 5. Untagged capability load.
  const float *untagged_a = __builtin_cheri_tag_clear(full_a);
  ExpectCheriTrap("untagged_cap", 60, kCapExTag,
                  [&]() { rvv_residual_add_f32(untagged_a, full_b, full_y, kMainElements); });
}

}  // namespace

extern "C" int main() {
  UartPuts("CHERIoT RVV residual_add test starting (vlen_bits=");
  UartPutDec(ReadVlenb() * 8);
  UartPuts(")\n");

  CheckPositivePrng();
  CheckPositiveRodata();
  CheckNegativeTraps();
  // Confirm vector execution still succeeds cleanly after trap recovery.
  CheckPositivePrng();

  UartPuts("ALL CHERIOT TESTS PASSED\n");
  ExitTohost(0);
}

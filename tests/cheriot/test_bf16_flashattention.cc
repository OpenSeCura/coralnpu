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

extern "C" void FlashAttentionRVV_Bf16(size_t Q_heads, size_t KV_heads, size_t Q_len, size_t KV_len,
                                       size_t Dim, const __bf16 *Q, const __bf16 *K,
                                       const __bf16 *V, __bf16 *Output);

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
using ::cheriot_harness::ScalarExpf;
using ::cheriot_harness::UartPuts;

// Fast path (Dim <= VLMAX at VLEN = 256 and 128): Q/O = 320 B (E=0), K/V = 400 B (E=0).
constexpr size_t kFastQH  = 4;
constexpr size_t kFastKVH = 2;
constexpr size_t kFastQ   = 2;
constexpr size_t kFastKV  = 5;
constexpr size_t kFastD   = 20;

// Strip-mined path (Dim > VLMAX at VLEN = 256 and 128): Q/O = 402 B (E=0), K/V = 804 B (E=1).
constexpr size_t kStripQH  = 3;
constexpr size_t kStripKVH = 2;
constexpr size_t kStripQ   = 1;
constexpr size_t kStripKV  = 3;
constexpr size_t kStripD   = 67;

constexpr size_t kMaxQO  = kStripQH * kStripQ * kStripD;
constexpr size_t kMaxKV  = kStripKVH * kStripKV * kStripD;
constexpr float kTol     = 2e-2f;
constexpr float kZeroTol = 1e-2f;

// Keep K/V in .bss (~1.6 KiB, within CHERIoT's 4 KiB cgp direct-access window)
// and place Q/O/expected (~1.2 KiB) on the stack so lld emits zero .got.
alignas(64) uint16_t g_k[kMaxKV];
alignas(64) uint16_t g_v[kMaxKV];

struct StackBuffers {
  alignas(64) uint16_t q[kMaxQO];
  alignas(64) uint16_t o[kMaxQO + 1];
  alignas(64) uint16_t expected[kMaxQO];
};

// Computes scalar FP32 FlashAttention with BF16 I/O matching FlashAttentionRVV_Bf16.
void ScalarFlashAttentionBf16(size_t q_heads, size_t kv_heads, size_t q_len, size_t kv_len,
                              size_t dim, const uint16_t *q, const uint16_t *k, const uint16_t *v,
                              uint16_t *out) {
  constexpr size_t kMaxScores = 16;
  AssertTrue(kv_len <= kMaxScores, 9, "kv_len exceeds scalar scores buffer");
  const float scale = 1.0f / __builtin_sqrtf(static_cast<float>(dim));
  float scores[kMaxScores];
  for (size_t qh = 0; qh < q_heads; ++qh) {
    // Match rvv_flashattention_kernel.cc interleaved GQA head mapping (qh % KV_heads).
    const size_t kv_h      = (kv_heads > 0) ? (qh % kv_heads) : 0;
    const uint16_t *k_base = k + kv_h * kv_len * dim;
    const uint16_t *v_base = v + kv_h * kv_len * dim;
    for (size_t qi = 0; qi < q_len; ++qi) {
      const uint16_t *q_row = q + (qh * q_len + qi) * dim;
      uint16_t *out_row     = out + (qh * q_len + qi) * dim;

      float max_s = -1e30f;
      for (size_t kj = 0; kj < kv_len; ++kj) {
        const uint16_t *k_row = k_base + kj * dim;
        float dot             = 0.0f;
        for (size_t d = 0; d < dim; ++d)
          dot += Bf16ToFloat(q_row[d]) * Bf16ToFloat(k_row[d]);
        const float s = dot * scale;
        scores[kj]    = s;
        if (s > max_s)
          max_s = s;
      }

      float sum_p = 0.0f;
      for (size_t kj = 0; kj < kv_len; ++kj) {
        scores[kj] = ScalarExpf(scores[kj] - max_s);
        sum_p += scores[kj];
      }
      const float inv_sum = 1.0f / sum_p;

      for (size_t d = 0; d < dim; ++d) {
        float acc = 0.0f;
        for (size_t kj = 0; kj < kv_len; ++kj) {
          acc += (scores[kj] * inv_sum) * Bf16ToFloat(v_base[kj * dim + d]);
        }
        out_row[d] = FloatToBf16Rne(acc);
      }
    }
  }
}

// Verifies FlashAttentionRVV_Bf16 on exact-bounded buffers.
void CheckPositive(StackBuffers *bufs, size_t qh, size_t kvh, size_t ql, size_t kvl, size_t d,
                   uint32_t seed, uint32_t fail_code, const char *label) {
  const size_t qo_len = qh * ql * d;
  const size_t kv_len = kvh * kvl * d;
  for (size_t i = 0; i < qo_len; ++i)
    bufs->q[i] = PrngBf16(&seed, 0.5f);
  for (size_t i = 0; i < kv_len; ++i) {
    g_k[i] = PrngBf16(&seed, 0.5f);
    g_v[i] = PrngBf16(&seed, 0.5f);
  }
  for (size_t i = 0; i < qo_len; ++i)
    bufs->o[i] = 0U;
  bufs->o[qo_len] = kCanaryBf16Bits;

  ScalarFlashAttentionBf16(qh, kvh, ql, kvl, d, bufs->q, g_k, g_v, bufs->expected);

  const uint16_t *cap_q = MakeRoCap(bufs->q, qo_len);
  const uint16_t *cap_k = MakeRoCap(g_k, kv_len);
  const uint16_t *cap_v = MakeRoCap(g_v, kv_len);
  uint16_t *cap_o       = MakeRwCap(bufs->o, qo_len);

  FlashAttentionRVV_Bf16(qh, kvh, ql, kvl, d, AsBf16(cap_q), AsBf16(cap_k), AsBf16(cap_v),
                         AsBf16(cap_o));

  AssertAllCloseBf16(bufs->o, bufs->expected, qo_len, kTol, kTol, fail_code,
                     "FlashAttentionRVV_Bf16 numerical mismatch");
  AssertTrue(bufs->o[qo_len] == kCanaryBf16Bits, fail_code + 1,
             "FlashAttentionRVV_Bf16 corrupted trailing canary");
  UartPuts("PASS ");
  UartPuts(label);
  UartPuts("\n");
}

// Analytical anchor independent of ScalarExpf: when Q = 0, every attention
// weight is uniform (1 / KV_len) and O equals the mean of V per head in BF16.
void CheckZeroQAnchor(StackBuffers *bufs) {
  constexpr size_t kQoLen = kFastQH * kFastQ * kFastD;
  constexpr size_t kKvLen = kFastKVH * kFastKV * kFastD;

  uint32_t seed = 0xabcdef01U;
  for (size_t i = 0; i < kQoLen; ++i) {
    bufs->q[i] = 0U;
    bufs->o[i] = 0U;
  }
  for (size_t i = 0; i < kKvLen; ++i) {
    g_k[i] = PrngBf16(&seed, 1.0f);
    g_v[i] = PrngBf16(&seed, 1.0f);
  }
  bufs->o[kQoLen] = kCanaryBf16Bits;

  for (size_t qh = 0; qh < kFastQH; ++qh) {
    const size_t kv_h      = qh % kFastKVH;
    const uint16_t *v_base = g_v + kv_h * kFastKV * kFastD;
    for (size_t qi = 0; qi < kFastQ; ++qi) {
      uint16_t *exp_row = bufs->expected + (qh * kFastQ + qi) * kFastD;
      for (size_t d = 0; d < kFastD; ++d) {
        float sum = 0.0f;
        for (size_t kj = 0; kj < kFastKV; ++kj)
          sum += Bf16ToFloat(v_base[kj * kFastD + d]);
        exp_row[d] = FloatToBf16Rne(sum / static_cast<float>(kFastKV));
      }
    }
  }

  const uint16_t *cap_q = MakeRoCap(bufs->q, kQoLen);
  const uint16_t *cap_k = MakeRoCap(g_k, kKvLen);
  const uint16_t *cap_v = MakeRoCap(g_v, kKvLen);
  uint16_t *cap_o       = MakeRwCap(bufs->o, kQoLen);

  FlashAttentionRVV_Bf16(kFastQH, kFastKVH, kFastQ, kFastKV, kFastD, AsBf16(cap_q), AsBf16(cap_k),
                         AsBf16(cap_v), AsBf16(cap_o));

  AssertAllCloseBf16(bufs->o, bufs->expected, kQoLen, kZeroTol, kZeroTol, 16,
                     "FlashAttentionRVV_Bf16 Q=0 analytical anchor mismatch");
  AssertTrue(bufs->o[kQoLen] == kCanaryBf16Bits, 17,
             "FlashAttentionRVV_Bf16 Q=0 run corrupted trailing canary");
  UartPuts("PASS positive_q_zero_anchor\n");
}

// Verifies five exact 2-byte CHERI bounds and permission traps across paths.
void CheckNegativeTraps(StackBuffers *bufs) {
  // 1–4. Strip-mined path traps (Q/O = 402 B E=0, K/V = 804 B E=1).
  {
    constexpr size_t kQoLen = kStripQH * kStripQ * kStripD;
    constexpr size_t kKvLen = kStripKVH * kStripKV * kStripD;
    const uint16_t *cap_q   = MakeRoCap(bufs->q, kQoLen);
    const uint16_t *cap_k   = MakeRoCap(g_k, kKvLen);
    const uint16_t *cap_v   = MakeRoCap(g_v, kKvLen);
    uint16_t *cap_o         = MakeRwCap(bufs->o, kQoLen);

    const uint16_t *short_k = MakeRoCap(g_k, kKvLen - 1);  // 802 B (exact E = 1).
    ExpectCheriTrap("strip_oob_load_k", 20, kCapExBounds, [&]() {
      FlashAttentionRVV_Bf16(kStripQH, kStripKVH, kStripQ, kStripKV, kStripD, AsBf16(cap_q),
                             AsBf16(short_k), AsBf16(cap_v), AsBf16(cap_o));
    });

    const uint16_t *short_v = MakeRoCap(g_v, kKvLen - 1);  // 802 B (exact E = 1).
    ExpectCheriTrap("strip_oob_load_v", 30, kCapExBounds, [&]() {
      FlashAttentionRVV_Bf16(kStripQH, kStripKVH, kStripQ, kStripKV, kStripD, AsBf16(cap_q),
                             AsBf16(cap_k), AsBf16(short_v), AsBf16(cap_o));
    });

    bufs->o[kQoLen - 1] = kCanaryBf16Bits;
    uint16_t *short_o   = MakeRwCap(bufs->o, kQoLen - 1);  // 400 B (exact E = 0).
    ExpectCheriTrap("strip_oob_store_o", 40, kCapExBounds, [&]() {
      FlashAttentionRVV_Bf16(kStripQH, kStripKVH, kStripQ, kStripKV, kStripD, AsBf16(cap_q),
                             AsBf16(cap_k), AsBf16(cap_v), AsBf16(short_o));
    });
    AssertTrue(bufs->o[kQoLen - 1] == kCanaryBf16Bits, 45,
               "strip bf16 FlashAttention OOB store corrupted canary");

    bufs->o[0]     = kCanaryBf16Bits;
    uint16_t *ro_o = const_cast<uint16_t *>(MakeRoCap(bufs->o, kQoLen));
    ExpectCheriTrap("strip_ro_store_o", 50, kCapExPermitStore, [&]() {
      FlashAttentionRVV_Bf16(kStripQH, kStripKVH, kStripQ, kStripKV, kStripD, AsBf16(cap_q),
                             AsBf16(cap_k), AsBf16(cap_v), AsBf16(ro_o));
    });
    AssertTrue(bufs->o[0] == kCanaryBf16Bits, 55,
               "strip bf16 FlashAttention RO store modified read-only destination");
  }

  // 5. Fast path OOB store on Output (159 BF16 = 318 B, exact E = 0).
  {
    constexpr size_t kQoLen = kFastQH * kFastQ * kFastD;
    constexpr size_t kKvLen = kFastKVH * kFastKV * kFastD;
    const uint16_t *cap_q   = MakeRoCap(bufs->q, kQoLen);
    const uint16_t *cap_k   = MakeRoCap(g_k, kKvLen);
    const uint16_t *cap_v   = MakeRoCap(g_v, kKvLen);

    bufs->o[kQoLen - 1] = kCanaryBf16Bits;
    uint16_t *short_o   = MakeRwCap(bufs->o, kQoLen - 1);
    ExpectCheriTrap("fast_oob_store_o", 60, kCapExBounds, [&]() {
      FlashAttentionRVV_Bf16(kFastQH, kFastKVH, kFastQ, kFastKV, kFastD, AsBf16(cap_q),
                             AsBf16(cap_k), AsBf16(cap_v), AsBf16(short_o));
    });
    AssertTrue(bufs->o[kQoLen - 1] == kCanaryBf16Bits, 65,
               "fast bf16 FlashAttention OOB store corrupted canary");
  }
}

}  // namespace

namespace cheriot_tests {

// Runs all BF16 FlashAttention positive and negative CHERI tests.
void RunBf16FlashAttentionTests() {
  StackBuffers bufs;
  CheckBf16HelpersSelfTest(8);
  UartPuts("PASS bf16_helpers_self_check\n");
  CheckScalarExpfSelfTest(10);
  UartPuts("PASS scalar_expf_self_check\n");
  CheckPositive(&bufs, kFastQH, kFastKVH, kFastQ, kFastKV, kFastD, 0x10203040U, 12,
                "positive_fast (4,2,2,5,20)");
  CheckZeroQAnchor(&bufs);
  CheckPositive(&bufs, kStripQH, kStripKVH, kStripQ, kStripKV, kStripD, 0x50607080U, 14,
                "positive_strip (3,2,1,3,67)");
  CheckNegativeTraps(&bufs);
  CheckPositive(&bufs, kFastQH, kFastKVH, kFastQ, kFastKV, kFastD, 0x10203040U, 70,
                "positive_fast_rerun");
  CheckPositive(&bufs, kStripQH, kStripKVH, kStripQ, kStripKV, kStripD, 0x50607080U, 72,
                "positive_strip_rerun");
}

}  // namespace cheriot_tests

#ifndef CHERIOT_NO_MAIN
extern "C" int main() {
  cheriot_harness::RunStandaloneSuite("bf16_flashattention",
                                      cheriot_tests::RunBf16FlashAttentionTests);
}
#endif

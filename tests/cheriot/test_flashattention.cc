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

extern "C" void FlashAttentionRVV(size_t Q_heads, size_t KV_heads, size_t Q_len, size_t KV_len,
                                  size_t Dim, const float *Q, const float *K, const float *V,
                                  float *Output);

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
using ::cheriot_harness::ScalarExpf;
using ::cheriot_harness::UartPuts;

// Fast path (Dim <= VLMAX at VLEN = 256 and 128): Q/O = 640 B (E=1), K/V = 800 B (E=1).
constexpr size_t kFastQH  = 4;
constexpr size_t kFastKVH = 2;
constexpr size_t kFastQ   = 2;
constexpr size_t kFastKV  = 5;
constexpr size_t kFastD   = 20;

// Strip-mined path (Dim > VLMAX at VLEN = 256 and 128): Q/O = 804 B (E=1), K/V = 1608 B (E=2).
constexpr size_t kStripQH  = 3;
constexpr size_t kStripKVH = 2;
constexpr size_t kStripQ   = 1;
constexpr size_t kStripKV  = 3;
constexpr size_t kStripD   = 67;

constexpr size_t kMaxQO  = kStripQH * kStripQ * kStripD;
constexpr size_t kMaxKV  = kStripKVH * kStripKV * kStripD;
constexpr float kTol     = 1e-2f;
constexpr float kZeroTol = 1e-5f;

// Keep K/V in .bss (3.3 KiB, within CHERIoT's 4 KiB cgp direct-access window)
// and place Q/O/expected (~2.5 KiB) on the 16 KiB stack so lld emits zero .got.
alignas(64) float g_k[kMaxKV];
alignas(64) float g_v[kMaxKV];

struct StackBuffers {
  alignas(64) float q[kMaxQO];
  alignas(64) float o[kMaxQO + 1];
  alignas(64) float expected[kMaxQO];
};

// Computes scalar FP32 FlashAttention matching rvv_flashattention_kernel.cc.
void ScalarFlashAttention(size_t q_heads, size_t kv_heads, size_t q_len, size_t kv_len, size_t dim,
                          const float *q, const float *k, const float *v, float *out) {
  constexpr size_t kMaxScores = 16;
  AssertTrue(kv_len <= kMaxScores, 9, "kv_len exceeds scalar scores buffer");
  const float scale = 1.0f / __builtin_sqrtf(static_cast<float>(dim));
  float scores[kMaxScores];
  for (size_t qh = 0; qh < q_heads; ++qh) {
    // Match rvv_flashattention_kernel.cc interleaved GQA head mapping (qh % KV_heads).
    const size_t kv_h   = (kv_heads > 0) ? (qh % kv_heads) : 0;
    const float *k_base = k + kv_h * kv_len * dim;
    const float *v_base = v + kv_h * kv_len * dim;
    for (size_t qi = 0; qi < q_len; ++qi) {
      const float *q_row = q + (qh * q_len + qi) * dim;
      float *out_row     = out + (qh * q_len + qi) * dim;

      float max_s = -1e30f;
      for (size_t kj = 0; kj < kv_len; ++kj) {
        const float *k_row = k_base + kj * dim;
        float dot          = 0.0f;
        for (size_t d = 0; d < dim; ++d)
          dot += q_row[d] * k_row[d];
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
          acc += (scores[kj] * inv_sum) * v_base[kj * dim + d];
        }
        out_row[d] = acc;
      }
    }
  }
}

// Verifies FlashAttentionRVV on exact-bounded buffers against ScalarFlashAttention.
void CheckPositive(StackBuffers *bufs, size_t qh, size_t kvh, size_t ql, size_t kvl, size_t d,
                   uint32_t seed, uint32_t fail_code, const char *label) {
  const size_t qo_len = qh * ql * d;
  const size_t kv_len = kvh * kvl * d;
  for (size_t i = 0; i < qo_len; ++i)
    bufs->q[i] = PrngFloat(&seed, 0.5f);
  for (size_t i = 0; i < kv_len; ++i) {
    g_k[i] = PrngFloat(&seed, 0.5f);
    g_v[i] = PrngFloat(&seed, 0.5f);
  }
  for (size_t i = 0; i < qo_len; ++i)
    bufs->o[i] = 0.0f;
  bufs->o[qo_len] = BitsToFloat(kCanaryBits);

  ScalarFlashAttention(qh, kvh, ql, kvl, d, bufs->q, g_k, g_v, bufs->expected);

  const float *cap_q = MakeRoCap(bufs->q, qo_len);
  const float *cap_k = MakeRoCap(g_k, kv_len);
  const float *cap_v = MakeRoCap(g_v, kv_len);
  float *cap_o       = MakeRwCap(bufs->o, qo_len);

  FlashAttentionRVV(qh, kvh, ql, kvl, d, cap_q, cap_k, cap_v, cap_o);

  AssertAllClose(bufs->o, bufs->expected, qo_len, kTol, kTol, fail_code,
                 "FlashAttentionRVV numerical mismatch");
  AssertTrue(FloatToBits(bufs->o[qo_len]) == kCanaryBits, fail_code + 1,
             "FlashAttentionRVV corrupted trailing canary");
  UartPuts("PASS ");
  UartPuts(label);
  UartPuts("\n");
}

// Analytical anchor independent of ScalarExpf: when Q = 0, every attention
// weight is uniform (1 / KV_len) and O equals the exact mean of V per head.
void CheckZeroQAnchor(StackBuffers *bufs) {
  constexpr size_t kQoLen = kFastQH * kFastQ * kFastD;
  constexpr size_t kKvLen = kFastKVH * kFastKV * kFastD;

  uint32_t seed = 0xabcdef01U;
  for (size_t i = 0; i < kQoLen; ++i) {
    bufs->q[i] = 0.0f;
    bufs->o[i] = 0.0f;
  }
  for (size_t i = 0; i < kKvLen; ++i) {
    g_k[i] = PrngFloat(&seed, 1.0f);
    g_v[i] = PrngFloat(&seed, 1.0f);
  }
  bufs->o[kQoLen] = BitsToFloat(kCanaryBits);

  for (size_t qh = 0; qh < kFastQH; ++qh) {
    const size_t kv_h   = qh % kFastKVH;
    const float *v_base = g_v + kv_h * kFastKV * kFastD;
    for (size_t qi = 0; qi < kFastQ; ++qi) {
      float *exp_row = bufs->expected + (qh * kFastQ + qi) * kFastD;
      for (size_t d = 0; d < kFastD; ++d) {
        float sum = 0.0f;
        for (size_t kj = 0; kj < kFastKV; ++kj)
          sum += v_base[kj * kFastD + d];
        exp_row[d] = sum / static_cast<float>(kFastKV);
      }
    }
  }

  const float *cap_q = MakeRoCap(bufs->q, kQoLen);
  const float *cap_k = MakeRoCap(g_k, kKvLen);
  const float *cap_v = MakeRoCap(g_v, kKvLen);
  float *cap_o       = MakeRwCap(bufs->o, kQoLen);

  FlashAttentionRVV(kFastQH, kFastKVH, kFastQ, kFastKV, kFastD, cap_q, cap_k, cap_v, cap_o);

  AssertAllClose(bufs->o, bufs->expected, kQoLen, kZeroTol, kZeroTol, 16,
                 "FlashAttentionRVV Q=0 analytical anchor mismatch");
  AssertTrue(FloatToBits(bufs->o[kQoLen]) == kCanaryBits, 17,
             "FlashAttentionRVV Q=0 run corrupted trailing canary");
  UartPuts("PASS positive_q_zero_anchor\n");
}

// Verifies five CHERI bounds and permission traps across strip and fast paths.
void CheckNegativeTraps(StackBuffers *bufs) {
  // 1–3 & 5. Strip-mined path traps (Q/O = 804 B E=1, K/V = 1608 B E=2).
  {
    constexpr size_t kQoLen = kStripQH * kStripQ * kStripD;
    constexpr size_t kKvLen = kStripKVH * kStripKV * kStripD;
    const float *cap_q      = MakeRoCap(bufs->q, kQoLen);
    const float *cap_k      = MakeRoCap(g_k, kKvLen);
    const float *cap_v      = MakeRoCap(g_v, kKvLen);
    float *cap_o            = MakeRwCap(bufs->o, kQoLen);

    const float *short_k = MakeRoCap(g_k, kKvLen - 1);  // 1604 B (exact E = 2).
    ExpectCheriTrap("strip_oob_load_k", 20, kCapExBounds, [&]() {
      FlashAttentionRVV(kStripQH, kStripKVH, kStripQ, kStripKV, kStripD, cap_q, short_k, cap_v,
                        cap_o);
    });

    const float *short_v = MakeRoCap(g_v, kKvLen - 1);  // 1604 B (exact E = 2).
    ExpectCheriTrap("strip_oob_load_v", 30, kCapExBounds, [&]() {
      FlashAttentionRVV(kStripQH, kStripKVH, kStripQ, kStripKV, kStripD, cap_q, cap_k, short_v,
                        cap_o);
    });

    bufs->o[kQoLen - 1] = BitsToFloat(kCanaryBits);
    float *short_o      = MakeRwCap(bufs->o, kQoLen - 1);  // 800 B (exact E = 1).
    ExpectCheriTrap("strip_oob_store_o", 40, kCapExBounds, [&]() {
      FlashAttentionRVV(kStripQH, kStripKVH, kStripQ, kStripKV, kStripD, cap_q, cap_k, cap_v,
                        short_o);
    });
    AssertTrue(FloatToBits(bufs->o[kQoLen - 1]) == kCanaryBits, 45,
               "strip FlashAttention OOB store corrupted canary");

    bufs->o[0]  = BitsToFloat(kCanaryBits);
    float *ro_o = const_cast<float *>(MakeRoCap(bufs->o, kQoLen));
    ExpectCheriTrap("strip_ro_store_o", 50, kCapExPermitStore, [&]() {
      FlashAttentionRVV(kStripQH, kStripKVH, kStripQ, kStripKV, kStripD, cap_q, cap_k, cap_v, ro_o);
    });
    AssertTrue(FloatToBits(bufs->o[0]) == kCanaryBits, 55,
               "strip FlashAttention RO store modified read-only destination");
  }

  // 4. Fast path OOB store on Output (159 floats = 636 B, exact E = 1).
  {
    constexpr size_t kQoLen = kFastQH * kFastQ * kFastD;
    constexpr size_t kKvLen = kFastKVH * kFastKV * kFastD;
    const float *cap_q      = MakeRoCap(bufs->q, kQoLen);
    const float *cap_k      = MakeRoCap(g_k, kKvLen);
    const float *cap_v      = MakeRoCap(g_v, kKvLen);

    bufs->o[kQoLen - 1] = BitsToFloat(kCanaryBits);
    float *short_o      = MakeRwCap(bufs->o, kQoLen - 1);
    ExpectCheriTrap("fast_oob_store_o", 60, kCapExBounds, [&]() {
      FlashAttentionRVV(kFastQH, kFastKVH, kFastQ, kFastKV, kFastD, cap_q, cap_k, cap_v, short_o);
    });
    AssertTrue(FloatToBits(bufs->o[kQoLen - 1]) == kCanaryBits, 65,
               "fast FlashAttention OOB store corrupted canary");
  }
}

}  // namespace

namespace cheriot_tests {

// Runs all FP32 FlashAttention positive and negative CHERI tests.
void RunFlashAttentionTests() {
  StackBuffers bufs;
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
  cheriot_harness::RunStandaloneSuite("flashattention", cheriot_tests::RunFlashAttentionTests);
}
#endif

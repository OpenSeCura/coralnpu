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

#ifndef TESTS_CHERIOT_ZVT_COMMON_H_
#define TESTS_CHERIOT_ZVT_COMMON_H_

#include <stddef.h>
#include <stdint.h>

// Shared ZVT v0.4 constants and non-inline declarations. All ZVT inline asm
// lives in zvt_base_helpers.cc, zvt_gemm_int8.cc, and zvt_gemm_fp32.cc so
// test_*.o stays on baseline ARCH_FLAGS without Zvt .riscv.attributes.
namespace cheriot_zvt {

inline constexpr uint32_t kZvtInt8Kmax   = 4;
inline constexpr uint32_t kZvtFp32Kmax   = 1;
inline constexpr uint32_t kTssTileStep4  = 4U << 27;
inline constexpr uint32_t kTssPatternRow = 0U;
inline constexpr uint32_t kTssPatternCol = 1U;

// Constructs an mtype CSR value from tm, tk, and mtwiden (Zvt v0.4).
inline constexpr uint32_t MtypeValue(uint32_t tm, uint32_t tk, uint32_t mtwiden) {
  return ((tm & 0x3FFFU) << 10) | ((tk & 0x7U) << 5) | (mtwiden & 0x3U);
}

// Constructs a Tile Subset Specifier (TSS): tile[30:27], pattern[26:24],
// index[23:0].
inline constexpr uint32_t Tss(uint32_t tile, uint32_t pattern, uint32_t index) {
  return ((tile & 0xFU) << 27) | ((pattern & 0x7U) << 24) | (index & 0x00FF'FFFFU);
}

// Implemented in zvt_base_helpers.cc (compiled once with zvtbase).
uint32_t ZvtConfigureAndReadMtype(uint32_t tm, uint32_t tk);
uint32_t ZvtVsetResetAndReadMtype();
void ZvtDiscard();
void ZvtPreloadTile32(uint32_t tile, const uint32_t *src, size_t ldc, size_t tm, size_t tn);
void ZvtStoreTile32(uint32_t tile, uint32_t *dst, size_t ldc, size_t tm, size_t tn);
void ZvtPreload2x2Tile32(const uint32_t *src, size_t ldc);
void ZvtStore2x2Vtse(uint32_t *dst, size_t ldc);
void ZvtStore2x2PairedRows(uint32_t *dst, size_t ldc);
void ZvtTileVtmvRoundtrip(const uint32_t *src, uint32_t *dst, size_t count, bool use_col);
void ZvtVtle32SingleRow(uint32_t tss, const uint32_t *src, size_t tn);
void ZvtVtse32SingleRow(uint32_t tss, uint32_t *dst, size_t tn);

// Implemented in zvt_gemm_int8.cc (compiled with zvtbase_zvti8i32mm).
void ZvtGemm2x2Int8(const uint8_t *interleaved_a, const uint8_t *interleaved_b, int32_t *out_c,
                    size_t ldc, size_t num_blocks, bool signed_a, bool signed_b,
                    const int32_t *preload_c, bool use_vtse);
void ZvtGemmSingleInt8(const uint8_t *a_t, size_t lda, const uint8_t *b, size_t ldb, int32_t *out_c,
                       size_t ldc, size_t m, size_t n, size_t k, bool signed_a, bool signed_b,
                       const int32_t *preload_c);

// Implemented in zvt_gemm_fp32.cc (compiled with zvtbase_zvtf32f32mm).
void ZvtGemm2x2Fp32(const float *interleaved_a, const float *interleaved_b, float *out_c,
                    size_t ldc, size_t num_blocks, const float *preload_c, bool use_vtse);
void ZvtGemmSingleFp32(const float *a_t, size_t lda, const float *b, size_t ldb, float *out_c,
                       size_t ldc, size_t m, size_t n, size_t k, const float *preload_c);

}  // namespace cheriot_zvt

#endif  // TESTS_CHERIOT_ZVT_COMMON_H_

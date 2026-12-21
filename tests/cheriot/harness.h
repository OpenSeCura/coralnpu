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

#ifndef TESTS_CHERIOT_HARNESS_H_
#define TESTS_CHERIOT_HARNESS_H_

#include <stddef.h>
#include <stdint.h>

// Global tohost exit word watched by mpact_secure_coral and OpenSeCura/cheriot.
// Writing 1 indicates PASS; writing ((code << 1) | 1) for code in 1..123
// indicates FAIL (avoiding 124, which mpact_secure_coral reserves for timeout).
extern "C" {
__attribute__((section(".tohost"), aligned(8), used)) inline volatile uint32_t tohost[2] = {0, 0};

// Bounded data-only capability to UART MMIO initialized by start.S.
__attribute__((aligned(8), used)) inline volatile uint32_t *g_uart_mmio = nullptr;

struct alignas(8) TrapFrame {
  void *saved_cra;
  void *saved_csp;
  void *saved_cgp;
  void *saved_cs0;
  void *saved_cs1;
  void *recover_pcc;
  uint32_t mcause;
  uint32_t mtval;
  uint32_t mepcc_addr;
  uint32_t trapped;
};

int run_expecting_trap_asm(void (*fn)(void *), void *arg, TrapFrame *frame);
}

static_assert(sizeof(TrapFrame) == 64, "TrapFrame size must match trap.S");
static_assert(offsetof(TrapFrame, recover_pcc) == 40,
              "TrapFrame::recover_pcc offset must match trap.S");
static_assert(offsetof(TrapFrame, mcause) == 48, "TrapFrame::mcause offset must match trap.S");
static_assert(offsetof(TrapFrame, trapped) == 60, "TrapFrame::trapped offset must match trap.S");

namespace cheriot_harness {

inline constexpr uint32_t kMcauseCheri      = 0x1c;
inline constexpr uint32_t kCapExBounds      = 0x01;
inline constexpr uint32_t kCapExTag         = 0x02;
inline constexpr uint32_t kCapExPermitLoad  = 0x12;
inline constexpr uint32_t kCapExPermitStore = 0x13;
inline constexpr uint32_t kCanaryBits       = 0xdeadbeefU;
inline constexpr uint16_t kCanaryBf16Bits   = 0xdeadU;

inline constexpr size_t kUartThrWordOffset = 0x00 / sizeof(uint32_t);
inline constexpr size_t kUartLsrWordOffset = 0x14 / sizeof(uint32_t);
inline constexpr uint32_t kUartLsrThre     = 0x20;

// Writes one byte to the 16550-compatible UART after polling LSR bit 5 (THRE).
inline void UartPutc(char c) {
  volatile uint32_t *uart = g_uart_mmio;
  if (uart == nullptr)
    return;
  while ((uart[kUartLsrWordOffset] & kUartLsrThre) == 0) {
  }
  uart[kUartThrWordOffset] = static_cast<uint32_t>(static_cast<uint8_t>(c));
}

// Writes a NUL-terminated ASCII string to the UART.
inline void UartPuts(const char *s) {
  while (*s != '\0') {
    UartPutc(*s++);
  }
}

// Writes a 32-bit unsigned integer to the UART as 0x-prefixed hex.
inline void UartPutHex32(uint32_t value) {
  static constexpr char kHex[] = "0123456789abcdef";
  UartPuts("0x");
  for (int shift = 28; shift >= 0; shift -= 4) {
    UartPutc(kHex[(value >> shift) & 0xf]);
  }
}

// Writes a 32-bit unsigned integer to the UART in decimal.
inline void UartPutDec(uint32_t value) {
  char buf[12];
  int len = 0;
  do {
    buf[len++] = static_cast<char>('0' + (value % 10));
    value /= 10;
  } while (value != 0);
  while (len > 0) {
    UartPutc(buf[--len]);
  }
}

// Signals simulation exit via tohost: code 0 passes; 1..123 indicate failure.
[[noreturn]] inline void ExitTohost(uint32_t code) {
  tohost[0] = (code << 1) | 1U;
  for (;;) {
  }
}

// Logs a failure message with code (1..123) over UART and exits via tohost.
[[noreturn]] inline void Fail(uint32_t code, const char *msg) {
  UartPuts("FAIL [code=");
  UartPutDec(code);
  UartPuts("]: ");
  UartPuts(msg);
  UartPutc('\n');
  ExitTohost(code);
}

// Fails via tohost with code and msg if cond is false.
inline void AssertTrue(bool cond, uint32_t code, const char *msg) {
  if (!cond)
    Fail(code, msg);
}

// Narrows base to exact bounds for count elements of T with permissions perms,
// asserting natural element alignment, valid tag, and exact byte length.
template <typename T>
inline T *MakeBoundedCap(T *base, size_t count, size_t perms) {
  const size_t byte_len = count * sizeof(T);
  const size_t addr     = __builtin_cheri_address_get(base);
  AssertTrue((addr & (alignof(T) - 1)) == 0, 2, "capability base is not naturally aligned");
  T *bounded = __builtin_cheri_bounds_set_exact(base, byte_len);
  bounded    = __builtin_cheri_perms_and(bounded, perms);
  AssertTrue(__builtin_cheri_tag_get(bounded), 3, "exact capability bounds failed (tag cleared)");
  AssertTrue(__builtin_cheri_length_get(bounded) == byte_len, 4,
             "capability length does not match requested byte count");
  return bounded;
}

// Returns an exact-bounded read-only (Load | Global) data capability.
template <typename T>
inline const T *MakeRoCap(const T *base, size_t count) {
  constexpr size_t kRoPerms = __CHERIOT_PERMISSION_LOAD__ | __CHERIOT_PERMISSION_GLOBAL__;
  return MakeBoundedCap(base, count, kRoPerms);
}

// Returns an exact-bounded read-write (Load | Store | Global) data capability.
template <typename T>
inline T *MakeRwCap(T *base, size_t count) {
  constexpr size_t kRwPerms =
      __CHERIOT_PERMISSION_LOAD__ | __CHERIOT_PERMISSION_STORE__ | __CHERIOT_PERMISSION_GLOBAL__;
  return MakeBoundedCap(base, count, kRwPerms);
}

// Returns an exact-bounded write-only (Store | Global) data capability.
template <typename T>
inline T *MakeWoCap(T *base, size_t count) {
  constexpr size_t kWoPerms = __CHERIOT_PERMISSION_STORE__ | __CHERIOT_PERMISSION_GLOBAL__;
  return MakeBoundedCap(base, count, kWoPerms);
}

// Reads the RVV vstart CSR.
inline uint32_t ReadVstart() {
  uint32_t vstart = 0;
  asm volatile("csrr %0, vstart" : "=r"(vstart));
  return vstart;
}

// Reads the RVV vlenb CSR (VLEN in bytes).
inline uint32_t ReadVlenb() {
  uint32_t vlenb = 0;
  asm volatile("csrr %0, vlenb" : "=r"(vlenb));
  return vlenb;
}

// Non-inlined trap verification body shared across all trap call sites; inline
// linkage ensures COMDAT deduplication in multi-TU Track 4 builds.
inline __attribute__((noinline)) void ExpectCheriTrapImpl(const char *name, uint32_t fail_code,
                                                          uint32_t expected_cause,
                                                          void (*fn)(void *), void *ctx) {
  TrapFrame frame    = {};
  const bool trapped = run_expecting_trap_asm(fn, ctx, &frame) != 0;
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

// Runs fn under the trap harness and verifies a CHERI trap with expected_cause.
template <typename Fn>
inline void ExpectCheriTrap(const char *name, uint32_t fail_code, uint32_t expected_cause,
                            const Fn &fn) {
  auto trampoline = [](void *ctx) { (*static_cast<const Fn *>(ctx))(); };
  ExpectCheriTrapImpl(name, fail_code, expected_cause, trampoline, const_cast<Fn *>(&fn));
}

// Runs a standalone test suite, logging header/footer and exiting via tohost.
template <typename Fn>
[[noreturn]] inline void RunStandaloneSuite(const char *suite_name, const Fn &run_suite) {
  UartPuts("CHERIoT RVV ");
  UartPuts(suite_name);
  UartPuts(" test starting (vlen_bits=");
  UartPutDec(ReadVlenb() * 8);
  UartPuts(")\n");

  run_suite();

  UartPuts("ALL CHERIOT TESTS PASSED\n");
  ExitTohost(0);
}

// Bit-casts an IEEE-754 float to uint32_t without strict-aliasing UB.
inline uint32_t FloatToBits(float f) {
  uint32_t bits = 0;
  __builtin_memcpy(&bits, &f, sizeof(bits));
  return bits;
}

// Bit-casts a uint32_t pattern to IEEE-754 float without strict-aliasing UB.
inline float BitsToFloat(uint32_t bits) {
  float f = 0.0f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
}

// Returns true iff x is finite (neither NaN nor +/-Inf) via IEEE-754 exponent.
inline bool IsFinite(float x) { return (FloatToBits(x) & 0x7f800000U) != 0x7f800000U; }

// Deterministic xorshift32 PRNG.
inline uint32_t NextPrng(uint32_t *state) {
  uint32_t x = *state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x;
  return x;
}

// Returns a deterministic dyadic float in [-scale, scale).
inline float PrngFloat(uint32_t *state, float scale = 1.0f) {
  const int32_t signed_val = static_cast<int32_t>(NextPrng(state) & 0x3fffU) - 8192;
  return static_cast<float>(signed_val) * (scale / 8192.0f);
}

// Returns a deterministic int8_t uniformly distributed in [lo, hi].
inline int8_t PrngInt8(uint32_t *state, int8_t lo, int8_t hi) {
  const uint32_t span = static_cast<uint32_t>(static_cast<int32_t>(hi) - lo) + 1U;
  return static_cast<int8_t>(static_cast<int32_t>(lo) +
                             static_cast<int32_t>(NextPrng(state) % span));
}

// Widens a BF16 bit pattern (stored as uint16_t) to IEEE-754 float32.
inline float Bf16ToFloat(uint16_t bits) { return BitsToFloat(static_cast<uint32_t>(bits) << 16); }

static_assert(sizeof(__bf16) == sizeof(uint16_t) && alignof(__bf16) == alignof(uint16_t),
              "__bf16 layout must match uint16_t");

// Pointer-only casts from uint16_t capabilities to __bf16 at kernel boundaries.
inline const __bf16 *AsBf16(const uint16_t *p) { return reinterpret_cast<const __bf16 *>(p); }
inline __bf16 *AsBf16(uint16_t *p) { return reinterpret_cast<__bf16 *>(p); }

// Rounds an IEEE-754 float32 to BF16 using Round-to-Nearest-Ties-to-Even (RNE).
// Uses pure uint32_t/uint16_t operations so test TUs emit zero scalar Zfbfmin.
inline uint16_t FloatToBf16Rne(float x) {
  const uint32_t bits = FloatToBits(x);
  // Canonicalize any NaN to positive BF16 qNaN (0x7fc0), matching RISC-V.
  if ((bits & 0x7fffffffU) > 0x7f800000U) {
    return 0x7fc0U;
  }
  // Preserve +/-Inf without carrying into NaN.
  if ((bits & 0x7f800000U) == 0x7f800000U) {
    return static_cast<uint16_t>(bits >> 16);
  }
  const uint32_t lsb = (bits >> 16) & 1U;
  return static_cast<uint16_t>((bits + 0x7fffU + lsb) >> 16);
}

// Returns a deterministic BF16 value (as uint16_t) in [-scale, scale).
inline uint16_t PrngBf16(uint32_t *state, float scale = 1.0f) {
  return FloatToBf16Rne(PrngFloat(state, scale));
}

// Logs a BF16 hex mismatch and fails via tohost.
[[noreturn]] inline __attribute__((noinline)) void FailBf16Mismatch(const char *kind, size_t idx,
                                                                    uint16_t actual,
                                                                    uint16_t expected,
                                                                    uint32_t fail_code,
                                                                    const char *msg) {
  UartPuts(kind);
  UartPuts(" at i=");
  UartPutDec(static_cast<uint32_t>(idx));
  UartPuts(" actual=");
  UartPutHex32(actual);
  UartPuts(" expected=");
  UartPutHex32(expected);
  UartPutc('\n');
  Fail(fail_code, msg);
}

// Checks bit-exact equality across n BF16 elements stored as uint16_t.
inline __attribute__((noinline)) void AssertExactBf16(const uint16_t *actual,
                                                      const uint16_t *expected, size_t n,
                                                      uint32_t fail_code, const char *msg) {
  for (size_t i = 0; i < n; ++i) {
    if (actual[i] != expected[i]) {
      FailBf16Mismatch("MISMATCH", i, actual[i], expected[i], fail_code, msg);
    }
  }
}

// Checks finite BF16 values and |actual - expected| <= atol + rtol*|expected|.
inline __attribute__((noinline)) void AssertAllCloseBf16(const uint16_t *actual,
                                                         const uint16_t *expected, size_t n,
                                                         float atol, float rtol, uint32_t fail_code,
                                                         const char *msg) {
  for (size_t i = 0; i < n; ++i) {
    const float a = Bf16ToFloat(actual[i]);
    const float e = Bf16ToFloat(expected[i]);
    if (!IsFinite(a) || !IsFinite(e)) {
      FailBf16Mismatch("NON-FINITE", i, actual[i], expected[i], fail_code, msg);
    }
    const float diff = __builtin_fabsf(a - e);
    const float tol  = atol + rtol * __builtin_fabsf(e);
    if (diff > tol) {
      FailBf16Mismatch("MISMATCH", i, actual[i], expected[i], fail_code, msg);
    }
  }
}

// Verifies software BF16 RNE conversion across ties-to-even, subnormals,
// overflow, signed zeros, infinities, NaNs, and round-trip widening.
inline void CheckBf16HelpersSelfTest(uint32_t fail_code) {
  struct Case {
    uint32_t f32_bits;
    uint16_t expected_bf16;
  };
  static constexpr Case kCases[] = {
      {0x00000000U, 0x0000U},  // +0.0
      {0x80000000U, 0x8000U},  // -0.0
      {0x00008000U, 0x0000U},  // subnormal tie -> even 0
      {0x00008001U, 0x0001U},  // subnormal above tie -> min subnormal
      {0x00018000U, 0x0002U},  // subnormal odd tie -> even 2
      {0x007f8000U, 0x0080U},  // subnormal carry -> min normal
      {0x3f808000U, 0x3f80U},  // +1.0 tie -> even
      {0x3f818000U, 0x3f82U},  // +1.0+1ulp tie -> even
      {0xbf808000U, 0xbf80U},  // -1.0 tie -> even
      {0xbf818000U, 0xbf82U},  // -1.0-1ulp tie -> even
      {0x7f7f8000U, 0x7f80U},  // +max finite overflow -> +Inf
      {0xff7f8000U, 0xff80U},  // -max finite overflow -> -Inf
      {0x7f800000U, 0x7f80U},  // +Inf
      {0xff800000U, 0xff80U},  // -Inf
      {0x7fc01234U, 0x7fc0U},  // qNaN -> canonical qNaN
      {0xff800001U, 0x7fc0U},  // negative sNaN -> canonical qNaN
  };
  for (size_t i = 0; i < sizeof(kCases) / sizeof(kCases[0]); ++i) {
    const uint16_t got = FloatToBf16Rne(BitsToFloat(kCases[i].f32_bits));
    if (got != kCases[i].expected_bf16) {
      FailBf16Mismatch("BF16_SELF_TEST", i, got, kCases[i].expected_bf16, fail_code,
                       "FloatToBf16Rne self-check failed");
    }
  }
  AssertTrue(FloatToBits(Bf16ToFloat(0x3fc0U)) == 0x3fc00000U, fail_code + 1,
             "Bf16ToFloat self-check failed");
}

// Checks finite values and |actual[i] - expected[i]| <= atol + rtol*|expected[i]|.
inline __attribute__((noinline)) void AssertAllClose(const float *actual, const float *expected,
                                                     size_t n, float atol, float rtol,
                                                     uint32_t fail_code, const char *msg) {
  for (size_t i = 0; i < n; ++i) {
    const float a = actual[i];
    const float e = expected[i];
    if (!IsFinite(a) || !IsFinite(e)) {
      UartPuts("NON-FINITE at i=");
      UartPutDec(static_cast<uint32_t>(i));
      UartPuts(" actual=");
      UartPutHex32(FloatToBits(a));
      UartPuts(" expected=");
      UartPutHex32(FloatToBits(e));
      UartPutc('\n');
      Fail(fail_code, msg);
    }
    const float diff = __builtin_fabsf(a - e);
    const float tol  = atol + rtol * __builtin_fabsf(e);
    if (diff > tol) {
      UartPuts("MISMATCH at i=");
      UartPutDec(static_cast<uint32_t>(i));
      UartPuts(" actual=");
      UartPutHex32(FloatToBits(a));
      UartPuts(" expected=");
      UartPutHex32(FloatToBits(e));
      UartPutc('\n');
      Fail(fail_code, msg);
    }
  }
}

// Checks exact equality across n int32_t elements.
inline __attribute__((noinline)) void AssertExactI32(const int32_t *actual, const int32_t *expected,
                                                     size_t n, uint32_t fail_code,
                                                     const char *msg) {
  for (size_t i = 0; i < n; ++i) {
    if (actual[i] != expected[i]) {
      UartPuts("MISMATCH at i=");
      UartPutDec(static_cast<uint32_t>(i));
      UartPuts(" actual=");
      UartPutHex32(static_cast<uint32_t>(actual[i]));
      UartPuts(" expected=");
      UartPutHex32(static_cast<uint32_t>(expected[i]));
      UartPutc('\n');
      Fail(fail_code, msg);
    }
  }
}

// Freestanding FP32 exp(x) reference using Cody-Waite range reduction and a
// degree-6 Horner polynomial on |r| <= ln(2)/2 (|rel err| < 2e-7).
inline float ScalarExpf(float x) {
  if (x != x)
    return x;
  if (x <= -88.0f)
    return 0.0f;
  if (x >= 88.7f)
    return __builtin_inff();

  constexpr float kInvLn2 = 1.4426950408889634f;
  constexpr float kLn2Hi  = 0.693145751953125f;
  constexpr float kLn2Lo  = 1.428606765330187e-6f;

  const float kf  = x * kInvLn2;
  const int32_t k = static_cast<int32_t>(kf + (kf >= 0.0f ? 0.5f : -0.5f));
  const float r   = (x - static_cast<float>(k) * kLn2Hi) - static_cast<float>(k) * kLn2Lo;

  float p = 1.38888889e-3f;          // 1/720
  p       = p * r + 8.33333333e-3f;  // 1/120
  p       = p * r + 4.16666667e-2f;  // 1/24
  p       = p * r + 1.66666667e-1f;  // 1/6
  p       = p * r + 5.0e-1f;         // 1/2
  p       = p * r + 1.0f;
  p       = p * r + 1.0f;

  // Split 2^k into two normal factors so k near +/-127 never wraps exponent bits.
  const int32_t k1   = k / 2;
  const int32_t k2   = k - k1;
  const float scale1 = BitsToFloat(static_cast<uint32_t>(k1 + 127) << 23);
  const float scale2 = BitsToFloat(static_cast<uint32_t>(k2 + 127) << 23);
  return (p * scale1) * scale2;
}

// Freestanding FP32 tanh(x) reference backed by ScalarExpf (|err| < 1e-6).
inline float ScalarTanhf(float x) {
  const float ax = __builtin_fabsf(x);
  if (ax < 0.05f) {
    const float x2 = x * x;
    return x * (1.0f + x2 * (-1.0f / 3.0f + x2 * (2.0f / 15.0f)));
  }
  const float e = ScalarExpf(-2.0f * ax);
  const float t = (1.0f - e) / (1.0f + e);
  return x < 0.0f ? -t : t;
}

// Verifies ScalarExpf against known FP64-derived reference constants and clamp.
inline void CheckScalarExpfSelfTest(uint32_t fail_code) {
  static constexpr float kInputs[5]   = {0.0f, 1.0f, -1.0f, -10.0f, -100.0f};
  static constexpr float kExpected[5] = {1.0f, 2.7182818f, 0.36787944f, 4.5399930e-5f, 0.0f};
  float actual[5];
  for (size_t i = 0; i < 5; ++i)
    actual[i] = ScalarExpf(kInputs[i]);
  AssertAllClose(actual, kExpected, /*n=*/4, /*atol=*/0.0f, /*rtol=*/2e-6f, fail_code,
                 "ScalarExpf self-check failed");
  AssertTrue(FloatToBits(actual[4]) == 0U, fail_code + 1, "ScalarExpf(-100) did not clamp to 0");
}

}  // namespace cheriot_harness

#endif  // TESTS_CHERIOT_HARNESS_H_

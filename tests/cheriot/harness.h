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

// Runs fn under the mscratchc-armed trap frame; returns true if a trap fired.
template <typename Fn>
inline bool RunExpectingTrap(const Fn &fn, TrapFrame *frame) {
  auto trampoline = [](void *ctx) { (*static_cast<const Fn *>(ctx))(); };
  return run_expecting_trap_asm(trampoline, const_cast<Fn *>(&fn), frame) != 0;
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

}  // namespace cheriot_harness

#endif  // TESTS_CHERIOT_HARNESS_H_

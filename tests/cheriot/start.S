/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

  .section .text.start, "ax", @progbits
  .globl _start
  .type _start, @function
  .balign 4
_start:
  /* Clear mscratchc (reset value is a tagged sealing root) so unexpected
   * traps fail closed instead of dereferencing an unarmed capability.
   * Note: cspecialrw with rs1 == zero decodes as read-only cspecialr, so
   * write null via a non-zero register (ct0). */
  li t0, 0
  cspecialw mscratchc, ct0

  /* Fetch MemoryRoot once in ca0. */
  cspecialr ca0, mtdc

  /* Set up cgp bounded to [_rw_start, _rw_end) and addressed at its exact
   * midpoint to match lld's getBiasedCGPOffset(). */
  lui t0, %hi(_rw_start)
  addi t0, t0, %lo(_rw_start)
  lui t1, %hi(_rw_end)
  addi t1, t1, %lo(_rw_end)
  sub t2, t1, t0
  csetaddr cgp, ca0, t0
  csetbounds cgp, cgp, t2
  srli t2, t2, 1
  cincoffset cgp, cgp, t2

  /* Set up csp bounded to [_stack_bottom, _stack_top) at _stack_top. */
  lui t0, %hi(_stack_bottom)
  addi t0, t0, %lo(_stack_bottom)
  lui t1, %hi(_stack_top)
  addi t1, t1, %lo(_stack_top)
  sub t2, t1, t0
  csetaddr csp, ca0, t0
  csetbounds csp, csp, t2
  csetaddr csp, csp, t1

  /* Zero .bss using MemoryRoot-derived capability in ca1. */
  lui t0, %hi(_bss_start)
  addi t0, t0, %lo(_bss_start)
  lui t1, %hi(_bss_end)
  addi t1, t1, %lo(_bss_end)
  csetaddr ca1, ca0, t0
.Lbss_loop:
  bgeu t0, t1, .Lbss_done
  csw zero, 0(ca1)
  cincoffset ca1, ca1, 4
  addi t0, t0, 4
  j .Lbss_loop
.Lbss_done:

  /* Derive bounded data-only UART capability (0x1000_0000, 0x100 bytes,
   * Load|Store|Global) from mtdc and publish it in g_uart_mmio. */
  lui t0, %hi(0x10000000)
  addi t0, t0, %lo(0x10000000)
  li t1, 0x100
  csetaddr ca1, ca0, t0
  csetbounds ca1, ca1, t1
  li t2, (__CHERIOT_PERMISSION_LOAD__ | __CHERIOT_PERMISSION_STORE__ | \
          __CHERIOT_PERMISSION_GLOBAL__)
  candperm ca1, ca1, t2
  lui t0, %hi(g_uart_mmio)
  addi t0, t0, %lo(g_uart_mmio)
  csetaddr ca2, ca0, t0
  csc ca1, 0(ca2)

  /* Install 4-byte-aligned mtcc derived from pcc via auipcc. */
  auipcc ca1, 0
  lui t0, %hi(_trap_entry)
  addi t0, t0, %lo(_trap_entry)
  csetaddr ca1, ca1, t0
  cspecialw mtcc, ca1

  /* Enable FP (mstatus.FS), Vector (mstatus.VS), and Matrix (mstatus.MS =
   * Initial, WARL-0 safe on non-ZVT cores) while preserving MPP. */
  li t0, 0x20006600
  csrs mstatus, t0

  /* Call C++ main(). */
  ccall main

  /* Fallback exit via tohost if main returns: (ret << 1) | 1. */
  slli a0, a0, 1
  ori a0, a0, 1
  cspecialr ca1, mtdc
  lui t0, %hi(tohost)
  addi t0, t0, %lo(tohost)
  csetaddr ca1, ca1, t0
  csw a0, 0(ca1)
.Lhalt:
  j .Lhalt
  .size _start, . - _start

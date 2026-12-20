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

/* TrapFrame layout (64 bytes, 8-byte aligned):
 *   0:  saved_cra    (cap)
 *   8:  saved_csp    (cap)
 *   16: saved_cgp    (cap)
 *   24: saved_cs0    (cap)
 *   32: saved_cs1    (cap)
 *   40: recover_pcc  (cap)
 *   48: mcause       (u32)
 *   52: mtval        (u32)
 *   56: mepcc_addr   (u32)
 *   60: trapped      (u32)
 */

  .section .text, "ax", @progbits

  .globl run_expecting_trap_asm
  .type run_expecting_trap_asm, @function
  .balign 4
/* int run_expecting_trap_asm(void (*fn)(void*), void* arg, TrapFrame* frame) */
run_expecting_trap_asm:
  /* Save RV32E callee-saved capabilities into TrapFrame (ca2). */
  csc cra, 0(ca2)
  csc csp, 8(ca2)
  csc cgp, 16(ca2)
  csc cs0, 24(ca2)
  csc cs1, 32(ca2)

  /* Record executable recovery capability (.Lrecover) in TrapFrame. */
  auipcc ct0, 0
  lui t1, %hi(.Lrecover)
  addi t1, t1, %lo(.Lrecover)
  csetaddr ct0, ct0, t1
  csc ct0, 40(ca2)

  /* Clear trapped flag, keep frame pointer in cs0 across normal call, and arm
   * mscratchc with the TrapFrame capability. */
  csw zero, 60(ca2)
  cmove cs0, ca2
  cspecialw mscratchc, ca2

  /* Invoke fn(arg). */
  cmove ct0, ca0
  cmove ca0, ca1
  cjalr cra, ct0

  /* Normal return (no trap occurred): disarm mscratchc (via non-zero reg
   * because rs1 == zero decodes as read-only cspecialr) and restore regs. */
  li t0, 0
  cspecialw mscratchc, ct0
  clc cra, 0(cs0)
  clc cs0, 24(cs0)
  li a0, 0
  cret

.balign 4
.Lrecover:
  /* Arrived via mret from _trap_entry; callee-saved caps already restored. */
  li a0, 1
  cret
  .size run_expecting_trap_asm, . - run_expecting_trap_asm

  .globl _trap_entry
  .type _trap_entry, @function
  .balign 4
_trap_entry:
  /* Atomically read and disarm mscratchc via non-zero ct1 so a double fault
   * cannot recurse. */
  li t1, 0
  cspecialrw ct0, mscratchc, ct1
  cgettag t1, ct0
  beqz t1, .Lunexpected_trap

  /* Record trap metadata into TrapFrame. */
  csrr t1, mcause
  csw t1, 48(ct0)
  csrr t1, mtval
  csw t1, 52(ct0)
  cspecialr ct1, mepcc
  cgetaddr t1, ct1
  csw t1, 56(ct0)
  li t1, 1
  csw t1, 60(ct0)

  /* Clear vstart before resuming subsequent vector operations. */
  csrwi vstart, 0

  /* Redirect mepcc to .Lrecover and restore RV32E callee-saved capabilities. */
  clc ct1, 40(ct0)
  cspecialw mepcc, ct1
  clc cra, 0(ct0)
  clc csp, 8(ct0)
  clc cgp, 16(ct0)
  clc cs0, 24(ct0)
  clc cs1, 32(ct0)
  mret

.Lunexpected_trap:
  /* Fail closed via tohost with code 99 (within 1..123) without relying on
   * potentially corrupted cgp or csp. */
  cspecialr ct0, mtdc
  lui t1, %hi(tohost)
  addi t1, t1, %lo(tohost)
  csetaddr ct0, ct0, t1
  li t1, ((99 << 1) | 1)
  csw t1, 0(ct0)
.Lunexpected_halt:
  j .Lunexpected_halt
  .size _trap_entry, . - _trap_entry

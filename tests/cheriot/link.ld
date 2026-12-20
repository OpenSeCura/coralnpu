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

/* Bare-metal CHERIoT linker script compatible with OpenSeCura/cheriot (256 KiB
 * contiguous RAM at 0x8000_0000) and parameterized for split SRAM in Track 4.
 *
 * Two CHERIoT lld invariants govern this layout:
 *  1. .rodata* lives inside executable .text (SHF_EXECINSTR) so lld's
 *     isPCCRelative() resolves constants via auipcc rather than RW cgp.
 *  2. All writable globals (.data*, .sdata*, .bss*, .sbss*, COMMON, tohost)
 *     share one combined RW output section so lld's getBiasedCGPOffset()
 *     resolves every auicgp symbol from one cgp midpoint.
 *  3. The stack lives outside the combined RW output section (at top of RAM)
 *     so llvm-objcopy -O binary stays compact (< 64 KiB).
 */

OUTPUT_ARCH(riscv)
ENTRY(_start)

PROVIDE(_stack_size = 16K);

MEMORY {
  RAM (rwx) : ORIGIN = 0x80000000, LENGTH = 256K
}

SECTIONS {
  . = ORIGIN(RAM);

  .text : {
    _text_start = .;
    KEEP(*(.text.start))
    *(.text .text.*)
    . = ALIGN(64);
    *(.rodata .rodata.*)
    *(.srodata .srodata.*)
    . = ALIGN(16);
    _text_end = .;
  } > RAM

  /* Single combined RW output section so cgp midpoint matches lld. */
  .rw ALIGN(4096) : {
    _rw_start = .;
    *(.data .data.*)
    *(.sdata .sdata.*)
    . = ALIGN(8);
    KEEP(*(.tohost))
    . = ALIGN(8);
    _bss_start = .;
    *(.bss .bss.*)
    *(.sbss .sbss.*)
    *(COMMON)
    . = ALIGN(16);
    _bss_end = .;
    _rw_end = .;
  } > RAM

  _stack_top = ORIGIN(RAM) + LENGTH(RAM);
  _stack_bottom = _stack_top - _stack_size;
  ASSERT(_rw_end <= _stack_bottom, "RW section overlaps stack")

  /* Fail at link time if static capability relocations or .got captable
   * entries are emitted (e.g. if .rw exceeds +/-2 KiB from cgp midpoint),
   * since start.S intentionally omits cheri_init_globals. */
  .cap_relocs_check : {
    *(.__cap_relocs __cap_relocs .chericap .chericap.* .got .got.*)
  } > RAM
  ASSERT(SIZEOF(.cap_relocs_check) == 0,
         "Static capability relocations or .got require cheri_init_globals")

  /DISCARD/ : {
    *(.eh_frame .eh_frame.*)
    *(.comment)
    *(.note.*)
  }
}

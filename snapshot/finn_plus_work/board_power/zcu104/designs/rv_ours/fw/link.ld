/* Copyright (C) 2026, Changhong Li. Kernel image (code, data, stack) from 0; test vectors after it. */
OUTPUT_ARCH(riscv)
ENTRY(_start)
MEMORY { RAM (rwx) : ORIGIN = 0, LENGTH = 4M }
SECTIONS {
  .text : { *(.text.start) *(.text*) } > RAM
  .rodata : { *(.rodata*) *(.srodata*) } > RAM
  .data : { *(.data*) *(.sdata*) } > RAM
  .bss : { *(.bss*) *(.sbss*) *(COMMON) } > RAM
  .stack (NOLOAD) : { . = ALIGN(16); . += DEFINED(__stack_size) ? __stack_size : 2048; _stack_top = .; } > RAM
  _kernel_end = .;
  .vectors : { *(.vectors) } > RAM
  .vbss (NOLOAD) : { *(.vbss) } > RAM
}

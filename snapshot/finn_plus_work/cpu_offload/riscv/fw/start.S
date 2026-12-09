// Copyright (C) 2026, Changhong Li
.section .text.start
.global _start
_start:
    la sp, _stack_top
    call main
    li t0, 0x10000004
    sw zero, 0(t0)
1:  j 1b

#ifndef _RT_H_
#define _RT_H_

// Copyright (C) 2026, Changhong Li

// Bare-metal runtime of the RISC-V offload benchmark (rt.c, compiled without Clava: Clava 3.5.3 prints the operands of

// GCC inline assembly as $0, which gas rejects).

#pragma once

#include <stdint.h>
uint32_t rdcycle();
uint32_t rdinstret();
void report(uint32_t tag, uint32_t value);
#endif

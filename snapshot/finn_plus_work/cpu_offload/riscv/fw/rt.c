// Copyright (C) 2026, Changhong Li
// Bare-metal runtime of the RISC-V offload benchmark: cycle and instruction counters, memory-mapped report port,
// memset / memcpy (gcc may emit calls to them).
#include <stddef.h>
#include <stdint.h>
#include "rt.h"

uint32_t rdcycle(void) {
    uint32_t c;
    __asm__ volatile("rdcycle %0" : "=r"(c));
    return c;
}

uint32_t rdinstret(void) {
    uint32_t c;
    __asm__ volatile("rdinstret %0" : "=r"(c));
    return c;
}

void report(uint32_t tag, uint32_t value) {
    *(volatile uint32_t *)0x10000000u = tag;
    *(volatile uint32_t *)0x10000000u = value;
}

void *memset(void *d, int c, size_t n) {
    unsigned char *p = d;
    while (n--) *p++ = (unsigned char)c;
    return d;
}

void *memcpy(void *d, const void *s, size_t n) {
    unsigned char *p = d;
    const unsigned char *q = s;
    while (n--) *p++ = *q++;
    return d;
}

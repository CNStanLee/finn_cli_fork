// Copyright (C) 2026, Changhong Li
// Deployed image of the RISC-V offload experiment, sized for the program memory of rv_soc.v: one kernel only
// (KERNEL = dense_fn from dense.h, or da_fn from the Clava-woven da_native.h), the 16 inputs read from and the 5
// outputs written to the memory-mapped IO port of rv_soc.v, forever.
#include <stdint.h>
#include KERNEL_H

#define IO (*(volatile int32_t *)0x10000000u)

int main(void) {
    int32_t x[16], y[8];
    for (;;) {
        for (int i = 0; i < 16; i++) x[i] = IO;
        KERNEL(x, y);
        for (int k = 0; k < 5; k++) IO = y[k];
    }
    return 0;
}

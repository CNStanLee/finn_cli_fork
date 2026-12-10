// Copyright (C) 2026, Changhong Li
// Board image of the RISC-V offload experiment for the power measurement on the ZCU104: the deployed program
// (cpu_offload/riscv/fw/deploy.c: one kernel, KERNEL = dense_fn from dense.h or da_fn from the Clava-woven
// da_native.h, results written to the memory-mapped port of rv_soc.v, forever) with one difference: the 16 inputs
// of every inference come from a table of VN real test vectors in the program memory (vectors.h) instead of the
// input port, because the board has nothing that would feed that port in step with the program. The processor is
// busy for as long as it is out of reset, and what it writes to the port repeats every VN inferences.
#include <stdint.h>
#include KERNEL_H
#include "vectors.h"

#define IO (*(volatile int32_t *)0x10000000u)

int main(void) {
    int32_t x[16], y[8];
    for (;;) {
        for (int v = 0; v < VN; v++) {
            for (int i = 0; i < 16; i++) x[i] = VX[v][i];
            KERNEL(x, y);
            for (int k = 0; k < 5; k++) IO = y[k];
        }
    }
    return 0;
}

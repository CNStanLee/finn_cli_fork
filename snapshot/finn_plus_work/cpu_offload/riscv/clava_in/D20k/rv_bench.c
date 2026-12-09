// Copyright (C) 2026, Changhong Li
// RISC-V soft-core offload experiment (HiPEAC, 2026-12-09): one JSC MLP on a PicoRV32 (RV32IM) soft core, as plain
// dense C (every weight, zeros included, dense.h) and as the da4ml adder graph emitted as native-integer C
// (da_native.h = emit_c.py --int32). Bare metal: the test inputs and the reference outputs of the integer network are
// linked in (vectors.h, section .vectors); every output is checked after the timed loop and the error count is reported.
// Clava (offload_rv.js) removes any '#pragma HLS' and inserts the cycle and instruction counters (rdcycle, rdinstret)
// around the measured loop of run_dense() and run_dan(); results go to the testbench through memory-mapped IO.
#include <stdint.h>
#include "dense.h"
#include "da_native.h"
#include "vectors.h"
#include "rt.h"

#define IO_DONE (*(volatile uint32_t *)0x10000004u)


void run_dense(void) {
    for (int s = 0; s < VN; s++) {
        dense_fn(VX[s], OUT[s]);
    }
}

void run_dan(void) {
    for (int s = 0; s < VN; s++) {
        da_fn(VX[s], OUT[s]);
    }
}

static uint32_t check(void) {
    uint32_t err = 0;
    for (int s = 0; s < VN; s++) {
        for (int k = 0; k < VOUT; k++) {
            err += OUT[s][k] != VY[s][k];
            OUT[s][k] = 0;
        }
    }
    return err;
}

int main(void) {
    report(1, VN);
    run_dense();
    report(2, check());
    run_dan();
    report(3, check());
    IO_DONE = 0;
    return 0;
}

// Copyright (C) 2026, Changhong Li
// Clava source-to-source step of the RISC-V soft-core offload experiment (HiPEAC, 2026-12-09). Input: the bare-metal
// benchmark (rv_bench.c) with the dense C network (dense.h) and the da4ml adder graph as native-integer C (da_native.h).
//  1. retarget the kernel to the soft core: remove every '#pragma HLS';
//  2. instrument: read the cycle and retired-instruction counters (rdcycle, rdinstret) before and after the measured
//     loop of run_dense() and run_dan(), and report the differences through memory-mapped IO.
import Query from "@specs-feup/lara/api/weaver/Query.js";

let removed = 0;
for (const $p of Query.search("pragma")) {
    if ($p.name === "HLS") {
        $p.detach();
        removed++;
    }
}
console.log(`offload_rv: removed ${removed} HLS pragmas`);

const tags = { run_dense: 16, run_dan: 32 };
let timed = 0;
for (const $f of Query.search("function")) {
    if (!$f.isImplementation || !($f.name in tags)) {
        continue;
    }
    const $loop = Query.searchFrom($f.body, "loop").first();   // the loop over the test inputs
    const t = tags[$f.name];
    $loop.insertBefore(`uint32_t clava_i0 = rdinstret(); uint32_t clava_c0 = rdcycle();`);
    $loop.insertAfter(`uint32_t clava_c1 = rdcycle(); uint32_t clava_i1 = rdinstret(); ` +
                      `report(${t}, clava_c1 - clava_c0); report(${t + 1}, clava_i1 - clava_i0);`);
    timed++;
}
console.log(`offload_rv: instrumented ${timed} kernel loops`);

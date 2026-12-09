// Copyright (C) 2026, Changhong Li
// Clava source-to-source step of the CPU offload experiment (HiPEAC, 2026-12-08). Input: the benchmark (bench.cc)
// with the dense C network (dense.h) and the da4ml adder graph emitted as Vitis HLS C++ (jsc_da.hh).
//  1. retarget the kernel to the CPU: remove every '#pragma HLS' (array partitioning, pipelining, inlining hints
//     that only an HLS tool understands);
//  2. instrument: time the measured loop of run_dense(), run_da() and run_dan() with Clava's Timer (C++ chrono, ns).
// The woven code is written to the output folder given on the command line (-o / -of) and compiled with g++.
import Query from "@specs-feup/lara/api/weaver/Query.js";
import Timer from "@specs-feup/clava/api/lara/code/Timer.js";
import { TimerUnit } from "@specs-feup/lara/api/lara/util/TimeUnits.js";

let removed = 0;
for (const $p of Query.search("pragma")) {
    if ($p.name === "HLS") {
        $p.detach();
        removed++;
    }
}
console.log(`offload: removed ${removed} HLS pragmas`);

const timer = new Timer(TimerUnit.NANOSECONDS);
let timed = 0;
for (const $f of Query.search("function")) {
    if (!$f.isImplementation || !["run_dense", "run_da", "run_dan"].includes($f.name)) {
        continue;
    }
    const $loop = Query.searchFrom($f.body, "loop").first();   // the outer loop over the repetitions
    timer.time($loop, `${$f.name} total time: `);
    timed++;
}
console.log(`offload: timed ${timed} kernel loops`);

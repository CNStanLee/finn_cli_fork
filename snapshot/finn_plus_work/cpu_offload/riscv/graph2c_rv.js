// Copyright (C) 2026, Changhong Li
// Clava step of the RISC-V soft-core offload with the adder graph itself as input (2026-12-10). Unlike offload_rv.js,
// which starts from C written by emit_c.py, this script reads the graph file that da4ml writes (DA_GRAPH =
// model/comb.json.gz) and generates the C kernel inside Clava:
//  1. generate: one C statement per operation of the graph (da_graph.mjs) is inserted into the empty da_fn() of the
//     kernel skeleton (da_native.h);
//  2. check: Clava rebuilds its AST, so Clang parses the generated kernel together with the benchmark;
//  3. instrument (measurement only, not needed for deployment): cycle and retired-instruction counters around the
//     measured loop of run_dense() and run_dan(), as in offload_rv.js.
import Query from "@specs-feup/lara/api/weaver/Query.js";
import Clava from "@specs-feup/clava/api/clava/Clava.js";
import { loadGraph, graphToC } from "./da_graph.mjs";

const graphPath = process.env.DA_GRAPH;
const { body, nOps, F } = graphToC(loadGraph(graphPath), true);
let filled = 0;
for (const $f of Query.search("function")) {
    if ($f.name !== "da_fn" || !$f.isImplementation) {
        continue;
    }
    for (const stmt of body) {
        $f.body.insertEnd(stmt);
    }
    filled++;
}
if (filled !== 1) {
    throw new Error(`graph2c_rv: expected one da_fn skeleton, found ${filled}`);
}
console.log(`graph2c_rv: ${nOps} graph operations written as ${body.length} C statements into da_fn (values scaled by 2^${F})`);
console.log(`graph2c_rv: rebuild (Clang parses the generated kernel): ${Clava.rebuild()}`);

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
console.log(`graph2c_rv: instrumented ${timed} kernel loops`);

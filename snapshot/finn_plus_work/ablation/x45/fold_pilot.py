"""2026-12-18 X45 pilot: `finn build` where the folding search of the sparse layers counts a weight memory of up to 64 words as LUTRAM
(as fold_probe2.py with depth 64) and the sparse layers it folds so get ram_style "distributed", so the hardware matches the estimate.
A trial of the proposed flow change without changing the tree.  usage: python3 fold_pilot.py <the arguments of finn build>"""
import sys
from importlib.metadata import entry_points

import finn.custom_op.fpgadataflow.matrixvectoractivation as mv
import finn.transformation.fpgadataflow.specialize_layers as sl

LIMIT = 64
orig_lutram = mv.memstream_in_lutram


def lutram(fpgapart, ram_style, depth, width):
    if ram_style == "auto" and depth <= LIMIT:
        return True
    return orig_lutram(fpgapart, ram_style, depth, width)


mv.memstream_in_lutram = lutram
orig_set = sl.SpecializeSparseMVAU._set_folding


def set_folding(self, inst, model, pe, simd, reorder=None):
    orig_set(self, inst, model, pe, simd, reorder)
    depth, width = inst._weight_memory_shape()
    if (self.fpgapart is not None and inst.get_nodeattr("ram_style") == "auto" and depth <= LIMIT
            and not orig_lutram(self.fpgapart, "auto", depth, width)):
        inst.set_nodeattr("ram_style", "distributed")
        print(f"fold_pilot: {inst.onnx_node.name} PE {pe} SIMD {simd}: weight memory {depth:g} x {width} in distributed RAM", flush=True)


sl.SpecializeSparseMVAU._set_folding = set_folding

# The guard matters: FINN starts its worker pools with "spawn", which imports this file again in every worker; without it each
# worker ran the whole build again, and r18_reorder_lr_12k restarted from step 1 for 42 hours (2026-12-18 to 12-20).
if __name__ == "__main__":
    ep = [e for e in entry_points(group="console_scripts") if e.name == "finn"][0]
    sys.argv = ["finn"] + sys.argv[1:]
    sys.exit(ep.load()())

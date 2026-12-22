# Copyright (C) 2026, Changhong Li
"""Placed resources of the LeNet-5 designs by kind of node, from the hierarchical utilisation reports."""
import re, sys, collections
H = "/mnt/data6/finn_plus_work/lenet_mx/hier/"
def rows(name):
    hdr = None
    for l in open(H + name + ".rpt"):
        if not l.startswith("|") or l.count("|") < 5: continue
        c = [x for x in l.rstrip("\n").split("|")[1:-1]]
        if "Instance" in c[0]: hdr = [x.strip() for x in c]; continue
        if hdr is None: continue
        depth = (len(c[0]) - len(c[0].lstrip())) // 2
        yield depth, c[0].strip(), dict(zip(hdr, [x.strip() for x in c]))
def kind(n):
    for k in ("ConvolutionInputGenerator", "StreamingDataWidthConverter", "StreamingFIFO", "Thresholding", "FusedLayers", "MVAU", "Pool", "FMPadding"):
        if n.startswith(k): return n if k in ("MVAU", "FusedLayers", "Thresholding") else k
    return "other: " + n
for name in sys.argv[1:]:
    t = collections.OrderedDict(); r = list(rows(name)); 
    d0 = min(d for d, n, _ in r if re.match(r"(MVAU|StreamingFIFO|Pool)", n))
    for d, n, v in r:
        if d == 0: print("==", name, "total", {k: v[k] for k in ("Total LUTs", "FFs", "RAMB36", "RAMB18", "URAM", "DSP Blocks") if k in v})
        if d != d0: continue
        a = t.setdefault(kind(n), [0, 0, 0, 0, 0]); 
        for i, x in enumerate((int(v["Total LUTs"]), int(v["FFs"]), 2 * int(v["RAMB36"]) + int(v["RAMB18"]), int(v.get("URAM", 0) or 0), int(v.get("DSP Blocks", 0) or 0))): a[i] += x
    for k, a in sorted(t.items()): print("  %-34s LUT %6d FF %6d BRAM18 %3d URAM %d DSP %3d" % (k, *a))
    print("  %-34s LUT %6d FF %6d BRAM18 %3d URAM %d DSP %3d" % ("sum", *[sum(a[i] for a in t.values()) for i in range(5)]))

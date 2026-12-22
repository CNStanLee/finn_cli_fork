# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""One line per node of a LeNet build: type, folding, estimated LUT / BRAM18 / DSP; and the totals.
usage: summarize.py BUILDDIR..."""
import json
import sys
from pathlib import Path

for b in sys.argv[1:]:
    r = Path(b) / "output" / "report"
    est = json.load(open(r / "estimate_layer_resources.json"))
    fold = json.load(open(r / "auto_folding_config.json")) if (r / "auto_folding_config.json").exists() else {}
    cyc = json.load(open(r / "estimate_layer_cycles.json")) if (r / "estimate_layer_cycles.json").exists() else {}
    perf = json.load(open(r / "estimate_network_performance.json")) if (r / "estimate_network_performance.json").exists() else {}
    print(f"== {Path(b).name}: est. throughput {perf.get('estimated_throughput_fps')}, total {est.get('total')}")
    for n, v in est.items():
        if n == "total" or not isinstance(v, dict):
            continue
        f = fold.get(n, {})
        fs = " ".join(f"{k}={f[k]}" for k in ("PE", "SIMD", "ram_style", "mem_mode", "weight_format") if k in f)
        print(f"  {n:28s} LUT {v.get('LUT', 0):>7} BRAM {v.get('BRAM_18K', 0):>4} DSP {v.get('DSP', 0):>3} cycles {cyc.get(n, ''):>7}  {fs}")

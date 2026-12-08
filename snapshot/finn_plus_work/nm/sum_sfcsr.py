"""Summarize nm_sfcsr.py: estimated cost of the sparse core relative to the dense layer.
usage: sum_sfcsr.py <files.jsonl>...
"""
import sys
import json
from collections import defaultdict

for path in sys.argv[1:]:
    rows = defaultdict(dict)
    for line in open(path):
        p = json.loads(line)
        rows[(p["n"], p["m"], p["cycles"])][p["mask"]] = p
    first = next(iter(rows.values()))["random"]
    print(f"\n{first['mw']}x{first['mh']} W{first['wbits']} dense={first['dense']['op']} (lane stride {first['stride']})")
    print("  N:M   cycles densePExSIMD | random        | adjacent      | lane          | lane, short index")
    for (n, m, cyc), d in sorted(rows.items(), key=lambda kv: (-kv[0][0] / kv[0][1], kv[0][1], kv[0][2])):
        de = d["random"]["dense"]
        line = f"  {n}:{m:<2d} {cyc:7d}   {de['pe']:3d}x{de['simd']:<2d}    |"
        for k in ("random", "adj", "lane"):
            s = d[k]["sparse"]
            line += f" {s['fill']:4.0%} {s['eq'] / d[k]['dense']['eq']:5.2f}x  |" if s else "      -       |"
        s = d["lane"].get("sparse_short")
        line += f" {s['idx']}b {s['eq'] / d['lane']['dense']['eq']:5.2f}x" if s else "  -"
        print(line)

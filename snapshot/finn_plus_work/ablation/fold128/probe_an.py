"""2026-12-18: the foldings SpecializeSparseMVAU judged for the layers of a shape, cheapest first (probe.jsonl of fold_probe.py).
usage: python3 probe_an.py probe.jsonl ROWSxCOLS [...]"""
import json
import sys

recs = [json.loads(l) for l in open(sys.argv[1])]
for want in sys.argv[2:]:
    r, c = map(int, want.split("x"))
    for x in recs:
        if x["shape"] != [r, c]:
            continue
        print(f"== {r}x{c} max cycles/vector {x['max_cycles']} max SIMD {x['max_simd']} chosen PE,SIMD,beats,order {x['result']}"
              f" ({len(x['candidates'])} judged)")
        cand = sorted(x["candidates"], key=lambda a: (a[4] is None, a[4] or 0))
        for pe, simd, beats, order, cost in cand[:14]:
            cyc = max(c // simd, beats)
            print(f"   PE {pe:3d} SIMD {simd:4d} order {order} beats {beats:4d} cycles {cyc:4d} slots {pe * simd:5d} cost {cost}")
        inf = [a for a in cand if a[4] is None]
        print(f"   ... {len(inf)} judged unusable, e.g. " + ", ".join(f"PE{a[0]}/SIMD{a[1]}/o{a[3]}/b{a[2]}" for a in inf[:8]))
        break

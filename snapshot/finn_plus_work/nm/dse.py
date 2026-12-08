"""Design space exploration for N:M sparsity on a single matrix-vector layer.

1. Fits a LUT model of the N:M prototype (mvu_nm.sv) to its out-of-context synthesis results
   (the configurations with the weights in block RAM, so that the LUTs are the datapath).
2. For every matrix, bit width, N:M and throughput (cycles per input vector of the dense
   folding FINN chooses), picks the cheapest folding of the prototype and compares, in LUT
   equivalents (LUT + 288 per RAMB18):
     dense    FINN's dense layer as the flow folds it (estimate of the flow)
     lean     the prototype with N = M: a dense layer of the same style as the N:M unit
     mux      the N:M unit: a multiplier takes one of M-N+1 inputs of the current word
     lane     the existing sparse core with the N:M groups along its lanes (flow estimate)
     short    the same with the index of a weight shortened to its place in its group
     random   the existing sparse core with an unstructured mask of the same sparsity
     DA       the fully unrolled adder graph (solver cost of an unstructured mask of about
              the same number of weights; one cycle per input vector whatever the target)

usage: dse.py [--fit] [--table] [--cybsec]
"""
import sys
import json
import math
import glob
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parse import result  # noqa: E402

NMS = ((4, 4), (2, 4), (1, 4), (2, 8), (1, 8), (2, 16), (1, 16))


def mux_luts(choices):
    """LUT6s per bit of a multiplexer of that many inputs."""
    return 0 if choices <= 1 else math.ceil(choices / 4)


def tree_bits(inputs, width):
    """Result bits of a binary adder tree over that many inputs of that width."""
    bits, level = 0, 1
    while inputs > 1:
        inputs = math.ceil(inputs / 2)
        bits += inputs * (width + level)
        level += 1
    return bits


def replay_luts(simd, abits, sf):
    """Distributed RAM of the replay buffer: 14 bits per 8 LUTs up to 32 words, 7 per 8 up
    to 64 words."""
    width = simd * abits
    return math.ceil(width * 8 / 14) if sf <= 32 else math.ceil(width * 8 / 7) * math.ceil(sf / 64)


def features(pe, simd, n, m, wbits, abits, accu, sf):
    per_row = (simd // m) * n
    mults = pe * per_row
    return [
        1.0,
        pe * accu,  # accumulators
        mults,  # multipliers
        pe * tree_bits(per_row, wbits + abits),  # adder trees
        mults * abits * mux_luts(m - n + 1),  # selection
    ]


def fit():
    """Non-negative least squares per bit width over the configurations with the weights in
    block RAM: the LUTs as logic are the datapath, the replay buffer is counted by itself."""
    from scipy.optimize import nnls

    rows = [r for d in glob.glob(str(HERE / "cfg" / "*")) if (r := result(d)) and r["ram"] == "block"]
    models, report = {}, []
    for w in sorted({r["WEIGHT_WIDTH"] for r in rows}):
        sel = [r for r in rows if r["WEIGHT_WIDTH"] == w]
        x = np.array([features(r["PE"], r["SIMD"], r["N"], r["M"], w, r["ACTIVATION_WIDTH"],
                               r["ACCU_WIDTH"], r["SF"]) for r in sel])
        y = np.array([r["LUT_logic"] for r in sel], dtype=float)
        coef, _ = nnls(x, y)
        models[w] = coef
        pred = x @ coef
        for r, p in zip(sel, pred):
            extra = replay_luts(r["SIMD"], r["ACTIVATION_WIDTH"], r["SF"])
            report.append((w, r["name"], r["N"], r["M"], r["PE"], r["SIMD"], r["LUT"], p + extra, r["B18"], r["FF"]))
    return models, report


def bram18(depth, width):
    if width <= 0:
        return 0
    if width == 1:
        return math.ceil(depth / 16384)
    if width == 2:
        return math.ceil(depth / 8192)
    if width <= 4:
        return math.ceil(depth / 4096) * math.ceil(width / 4)
    if width <= 9:
        return math.ceil(depth / 2048) * math.ceil(width / 9)
    if width <= 18 or depth > 512:
        return math.ceil(depth / 1024) * math.ceil(width / 18)
    return math.ceil(depth / 512) * math.ceil(width / 36)


def accu_bits(mw, n, m, wbits, abits):
    """Accumulator of a row whose mw*n/m weights and all activations are at their maximum."""
    bound = (mw * n // m) * (2 ** (wbits - 1) - 1) * (2**abits - 1)
    return bound.bit_length() + 1


def best_mux(mw, mh, n, m, wbits, abits, cycles, models, word_max=36, lutram=False):
    """Cheapest folding of the N:M unit within the cycles per input vector.

    As for the dense layer (mvau_wwidth_max), the weight word of a row is limited to
    word_max bits; a row of the N:M unit stores N*(W+offset) bits per M inputs, so that its
    input words can be wider. lutram: put a weight memory into LUTs where that is cheaper
    than block RAM at 288 LUTs per RAMB18.
    """
    coef = models[wbits]
    accu = accu_bits(mw, n, m, wbits, abits)
    sel = (m - n).bit_length() if m > n else 0
    out = None
    for pe in (d for d in range(1, mh + 1) if mh % d == 0):
        for simd in (d for d in range(m, mw + 1, m) if mw % d == 0):
            if simd > m and (simd // m) * n * (wbits + sel) > word_max:
                continue
            sf, nf = mw // simd, mh // pe
            if sf * nf > cycles:
                continue
            lut = float(np.dot(coef, features(pe, simd, n, m, wbits, abits, accu, sf)))
            lut += replay_luts(simd, abits, sf)
            width, depth = pe * (simd // m) * n * (wbits + sel), sf * nf
            bram = bram18(depth, width)
            mem_lut = 0
            if lutram and width * math.ceil(depth / 64) < 288 * bram:
                mem_lut, bram = width * math.ceil(depth / 64), 0
            streams = simd * abits + pe * accu
            cand = dict(eq=lut + mem_lut + 288 * bram, lut=lut + mem_lut, bram=bram, pe=pe, simd=simd,
                        cycles=sf * nf, mults=pe * (simd // m) * n, streams=streams,
                        mem_kbit=width * depth / 1000)
            if out is None or (cand["eq"] + streams, pe * simd) < (out["eq"] + out["streams"], out["pe"] * out["simd"]):
                out = cand
    return out


def da_luts(mw, mh, wbits, nonzeros):
    """DA cost for about that many weights, interpolated over the unstructured sweep."""
    pts = {}
    for path in glob.glob(f"/mnt/data6/finn_plus_work/threshold/out/{mw}x{mh}_w{wbits}_auto_random.jsonl"):
        for line in open(path):
            p = json.loads(line)
            if p["da"] and "eq" in p["da"]:
                pts[p["nonzeros"]] = p["da"]["eq"] + p["da"]["streams"]
    if len(pts) < 2:
        return None
    xs = sorted(pts)
    if nonzeros > xs[-1] or nonzeros < xs[0]:
        return None
    return float(np.interp(nonzeros, xs, [pts[x] for x in xs]))


def table(models, only=("1:4",)):
    """All in LUT equivalents with every weight memory in block RAM, as the flow counts."""
    for path in sorted(glob.glob(str(HERE / "sfcsr" / "*.jsonl"))):
        rows = {}
        for line in open(path):
            p = json.loads(line)
            rows.setdefault((p["n"], p["m"], p["cycles"]), {})[p["mask"]] = p
        if not rows:
            continue
        first = next(iter(rows.values()))["random"]
        mw, mh, w = first["mw"], first["mh"], first["wbits"]
        if w not in models or first["impl"] != "auto":
            continue
        print(f"\n{mw}x{mh} W{w}A{w}  (FINN dense: {first['dense']['op']})")
        print("  N:M   cyc/vec | FINN dense  lean dense |   mux  (PExSIMD) /lean  /FINN |  lane   short  random |    DA  | cheapest")
        for (n, m, cyc), d in sorted(rows.items(), key=lambda kv: (-kv[0][0] / kv[0][1], kv[0][1], kv[0][2])):
            if only and f"{n}:{m}" not in only:
                continue
            ref = d["random"]["dense"]["eq"]
            lean = best_mux(mw, mh, m, m, w, w, cyc, models)
            mux = best_mux(mw, mh, n, m, w, w, cyc, models)
            lane = d["lane"]["sparse"]
            short = d["lane"].get("sparse_short")
            rnd = d["random"]["sparse"]
            da = da_luts(mw, mh, w, d["lane"]["nonzeros"])
            cands = {"mux": mux["eq"], "lane": lane["eq"] if lane else None, "DA": da, "dense": min(ref, lean["eq"])}
            best = min((v, k) for k, v in cands.items() if v is not None)[1]

            def rel(v):
                return "   -  " if v is None else f"{v / ref:5.2f}x"

            print(
                f"  {n}:{m:<2d} {cyc:8d} | {ref:8.0f}    {lean['eq']:8.0f}  | {mux['eq']:6.0f} ({mux['pe']:3d}x{mux['simd']:<3d}) "
                f"{mux['eq'] / lean['eq']:4.2f}x {rel(mux['eq'])} | {rel(lane['eq'] if lane else None)} "
                f"{rel(short['eq'] if short else None)} {rel(rnd['eq'] if rnd else None)} | {rel(da)} | {best}"
            )


def ratios(models):
    """The N:M unit against the dense unit of the same style, at the same throughput."""
    print("N:M unit / dense unit of the same style (model, weight memories in block RAM), by cycles per input vector")
    for w in sorted(models):
        for mw, mh in ((256, 64), (256, 256), (1024, 256)):
            print(f"  W{w}A{w} {mw}x{mh}:")
            for n, m in NMS[1:]:
                line = f"    {n}:{m:<2d} "
                for cyc in (16, 64, 256, 1024, 4096):
                    lean = best_mux(mw, mh, m, m, w, w, cyc, models)
                    mux = best_mux(mw, mh, n, m, w, w, cyc, models)
                    line += "    -   " if not (lean and mux) else f"  @{cyc}: {mux['eq'] / lean['eq']:4.2f}x"
                print(line)


def crossover(models):
    """Where the unrolled adder graph gets cheaper than the N:M unit."""
    print("N:M unit against the unrolled adder graph (DA), LUT equivalents incl. stream bits")
    for w, mw, mh in ((2, 256, 64), (4, 256, 64), (2, 256, 256), (4, 256, 256)):
        for n, m in ((1, 4), (1, 8), (1, 16)):
            da = da_luts(mw, mh, w, mw * mh * n // m)
            if da is None:
                continue
            line = f"  W{w} {mw}x{mh} {n}:{m:<2d} DA {da:6.0f} |"
            for cyc in (1, 2, 4, 8, 16, 32, 64):
                mux = best_mux(mw, mh, n, m, w, w, cyc, models, word_max=10**9)
                line += f" @{cyc}: {'-' if mux is None else format((mux['eq'] + mux['streams']) / da, '4.2f') + 'x'}"
            print(line)


if __name__ == "__main__":
    models, report = fit()
    if "--fit" in sys.argv:
        for w, coef in models.items():
            print(f"W{w}: LUT = {coef[0]:.0f} + {coef[1]:.2f}*PE*ACC + {coef[2]:.2f}*mults + "
                  f"{coef[3]:.2f}*tree bits + {coef[4]:.2f}*mults*A*muxluts + replay buffer")
        print(f"{'config':18s} N:M  PExSIMD   LUT  model  error | B18   FF")
        for w, name, n, m, pe, simd, lut, pred, b18, ff in sorted(report):
            print(f"{name:18s} {n}:{m:<2d} {pe:3d}x{simd:<3d} {lut:5d} {pred:6.0f} {pred / lut - 1:+6.1%} | {b18:3d} {ff:5d}")
    if "--table" in sys.argv:
        only = [a for a in sys.argv[1:] if ":" in a]
        table(models, only or ("2:4", "1:4", "1:8", "1:16"))
    if "--ratios" in sys.argv:
        ratios(models)
    if "--crossover" in sys.argv:
        crossover(models)

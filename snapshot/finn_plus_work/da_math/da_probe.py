"""Where is the headroom of the unrolled adder graph (alkaid / da4ml) on sparse matrices?

A  how much does sharing between outputs save: cost of the whole matrix against the sum of
   the costs of its rows solved one by one, by sparsity
B  what do weights with fewer signed digits cost: weights as they are, rounded to at most
   two signed digits, rounded to a power of two
usage: da_probe.py
"""
import sys
import time
import numpy as np
from qonnx.core.datatype import DataType

sys.path.insert(0, "/mnt/data6/finn_plus_work/threshold")
from common import make_weights  # noqa: E402
from finn.custom_op.fpgadataflow.rtl.da_codegen import da_cost_estimate  # noqa: E402


def csd_digits(v):
    """Nonzero digits of the canonical signed digit form of an integer."""
    v, n = abs(int(v)), 0
    while v:
        if v & 1:
            n += 1
            v += 1 if (v & 3) == 3 else -1
        v >>= 1
    return n


def round_digits(w, k, qmax):
    """Nearest value with at most k signed digits, zeros stay zero."""
    allowed = np.array([v for v in range(1, 2 * qmax + 2) if csd_digits(v) <= k and v <= qmax + 1])
    allowed = allowed[allowed <= qmax] if k > 1 else allowed[allowed <= qmax + 1]
    allowed = allowed[allowed <= qmax]
    out = np.zeros_like(w)
    nz = w != 0
    mags = np.abs(w[nz])
    idx = np.abs(mags[:, None] - allowed[None, :]).argmin(axis=1)
    out[nz] = np.sign(w[nz]) * allowed[idx]
    return out


def cost(w, abits, hard_dc=2):
    t = time.time()
    r = da_cost_estimate(w, DataType[f"UINT{abits}"], hard_dc=hard_dc)
    r["s"] = time.time() - t
    return r


mw, mh = 256, 64
print("A: sharing between outputs (256x64, weights and activations of the same width)")
print("   W  sparsity nonzeros | whole matrix: cost adders depth | rows one by one: cost | saved by sharing | cost/nonzero digit")
for wbits in (2, 4, 8):
    for s in (0.5, 0.75, 0.9, 0.95):
        w = make_weights(mw, mh, wbits, s, 0, "random")
        nnz = int(np.count_nonzero(w))
        digits = int(sum(csd_digits(v) for v in w[w != 0]))
        whole = cost(w, wbits)
        if whole["s"] > 60:
            print(f"   {wbits}  {s:5.0%}  slow"); continue
        rows = sum(cost(w[:, [j]], wbits)["da_cost"] for j in range(mh) if np.any(w[:, j]))
        print(f"   {wbits}  {s:6.1%}  {nnz:6d}  |  {whole['da_cost']:8.0f} {whole['da_adders']:6d} {whole['da_depth']:5.1f}"
              f"      |  {rows:8.0f}            |  {1 - whole['da_cost'] / rows:6.1%}         | {whole['da_cost'] / digits:5.2f} ({digits / nnz:4.2f} digits/weight)", flush=True)

print("\nB: weights with fewer signed digits (256x64, 90 % zeros)")
for wbits in (4, 8):
    w = make_weights(mw, mh, wbits, 0.9, 0, "random")
    qmax = 2 ** (wbits - 1) - 1
    base = cost(w, wbits)
    line = f"   W{wbits}: as trained {base['da_cost']:.0f} ({sum(csd_digits(v) for v in w[w != 0]) / np.count_nonzero(w):.2f} digits/weight)"
    for k, name in ((2, "<= 2 digits"), (1, "power of two")):
        r = round_digits(w, k, qmax)
        c = cost(r, wbits)
        err = np.abs(r - w)[w != 0].mean() / np.abs(w[w != 0]).mean()
        line += f" | {name}: {c['da_cost']:.0f} = {c['da_cost'] / base['da_cost']:.2f}x (mean weight change {err:.1%})"
    print(line, flush=True)

"""DA-aware refinement of an HGQ model: the adder graph pays for the nonzero signed digits of a
weight, not for its bit width, so drop the lowest nonzero digit of a weight (or the whole weight)
wherever the accuracy on held-out training data stays within a budget. No retraining.

usage: refine.py CKPT.keras OUT.keras [BUDGET_PERCENT=0.05] [PASSES=3]
"""
import os
import sys
os.environ["KERAS_BACKEND"] = "torch"
sys.path.append("/mnt/data6/finn_plus_work/hgq/site")
import json
import numpy as np
import torch
import keras
import hgq  # noqa: F401

torch.set_num_threads(4)
ck, out = sys.argv[1], sys.argv[2]
budget = float(sys.argv[3]) / 100 if len(sys.argv) > 3 else 0.0005
passes = int(sys.argv[4]) if len(sys.argv) > 4 else 3
model = keras.models.load_model(ck, compile=False)
d = np.load("/mnt/data6/finn_plus_work/jsc/data/jsc.npz")
nv = len(d["xtr"]) // 10
xv, yv = torch.from_numpy(d["xtr"][-nv:]), torch.from_numpy(d["ytr"][-nv:])
xs, ys = xv[:20000], yv[:20000]  # screening subset
xt, yt = torch.from_numpy(d["xte"]), torch.from_numpy(d["yte"])
F = 20  # all quantised weights are integers at this many fractional bits


def acc(x, y):
    with torch.no_grad():
        return float((model(x, training=False).argmax(1) == y).float().mean())


def lowest_digit(n):
    """Lowest nonzero signed digit (CSD) of an integer, as a signed power of two."""
    if n == 0:
        return 0
    s, m, k = (1 if n > 0 else -1), abs(n), 0
    while m:
        if m & 1:
            return s * (1 if (m & 3) == 1 or m == 1 else -1) * (1 << k)
        m >>= 1; k += 1
    return 0


def digits(n):
    c = 0
    while n:
        n -= lowest_digit(n); c += 1
    return c


layers = [l for l in model.layers if hasattr(l, "kq")]
full0 = acc(xv, yv)
base = cur = acc(xs, ys)
test0 = acc(xt, yt)
count0 = sum(digits(int(v)) for l in layers for v in np.round(np.asarray(l.qkernel.detach(), dtype=np.float64) * 2**F).astype(np.int64).ravel())
removed = 0
for p in range(passes):
    changed = 0
    for l in layers:
        q = np.asarray(l.qkernel.detach(), dtype=np.float64)
        qi = np.round(q * 2**F).astype(np.int64)
        assert np.array_equal(qi / 2**F, q)
        raw = np.array(keras.ops.convert_to_numpy(l.kernel)).copy()
        # smallest change first
        cands = sorted(((abs(lowest_digit(int(v))), idx) for idx, v in np.ndenumerate(qi) if v != 0))
        for _, idx in cands:
            v = int(qi[idx])
            new = v - lowest_digit(v)
            old_raw = raw[idx]
            raw[idx] = new / 2**F
            l.kernel.assign(raw)
            got = float(l.qkernel.detach()[idx])
            a = acc(xs, ys) if got == new / 2**F else -1.0
            if a >= cur - budget / 20 and a >= base - budget:
                cur, qi[idx], changed = a, new, changed + 1
            else:
                raw[idx] = old_raw
                l.kernel.assign(raw)
    removed += changed
    if not changed:
        break
count1 = sum(digits(int(v)) for l in layers for v in np.round(np.asarray(l.qkernel.detach(), dtype=np.float64) * 2**F).astype(np.int64).ravel())
model.save(out)
print(json.dumps(dict(ckpt=os.path.basename(ck), val_before=full0, val_after=acc(xv, yv), test_before=test0, test_after=acc(xt, yt), digits_before=count0, digits_after=count1, removed=removed)))

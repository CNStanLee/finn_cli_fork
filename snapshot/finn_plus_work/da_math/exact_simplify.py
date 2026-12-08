"""A: decision-preserving weight simplification of unrolled MatMul/MultiThreshold chains.

A neuron followed by thresholds only needs to know which thresholds w.x reaches, not w.x.
For every neuron this looks for integer weights w' with fewer signed digits (CSD) and
thresholds t' such that, for every input x of the box the layer can see,

    w.x >= t_k   <=>   w'.x >= t'_k        for every threshold k,

so the layer computes the same function and the network the same outputs, bit for bit.
For a candidate w' the admissible t'_k are (L_k, U_k] with

    U_k = min { w'.x : w.x >= t_k },   L_k = max { w'.x : w.x <= t_k - 1 }

over the integer box (two small integer programs); w' realizes the threshold function iff
L_k < U_k for every k. The search is greedy: first a common down-scaling of the weights,
then every weight in turn to zero or to the nearest value with fewer signed digits. A layer
whose thresholds are a shift (equally spaced by a power of two) stays a shift. The last
MatMul (the outputs) is kept, its sums are outputs.

usage: exact_simplify.py MODEL_int.onnx OUT.json [--layers 0,1,...] [--neurons N]
"""
import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from scipy.optimize import Bounds, LinearConstraint, milp

from finn.custom_op.fpgadataflow.rtl import da_codegen as dc

INF = float("inf")


def csd_digits(v: int) -> int:
    """Nonzero digits of the canonical signed digit form of an integer."""
    v, n = abs(int(v)), 0
    while v:
        if v & 1:
            n += 1
            v += 1 if (v & 3) == 3 else -1
        v >>= 1
    return n


def digits(w: np.ndarray) -> int:
    return int(sum(csd_digits(v) for v in w))


@dataclass
class Box:
    """Integer input box: x_i = lo_i + step_i * b_i with b_i in [0, n_i]."""

    lo: np.ndarray
    step: np.ndarray
    n: np.ndarray

    @property
    def hi(self) -> np.ndarray:
        return self.lo + self.step * self.n

    def extremes(self, w: np.ndarray) -> tuple[float, float]:
        a, b = w * self.lo, w * self.hi
        return float(np.minimum(a, b).sum()), float(np.maximum(a, b).sum())


class Checker:
    """The two integer programs for one neuron, over the inputs its weights touch."""

    def __init__(self, box: Box):
        self.box = box
        self.calls = 0

    def _opt(self, c: np.ndarray, a: np.ndarray, lb: float, ub: float, idx: np.ndarray, sense: int) -> float:
        """sense * max/min of c.x subject to lb <= a.x <= ub over the box (only idx vary)."""
        if len(idx) == 0:
            return INF * -sense if not (lb <= 0 <= ub) else 0.0
        lo, st, n = self.box.lo[idx], self.box.step[idx], self.box.n[idx]
        cc, aa = c[idx] * st, a[idx] * st
        c0, a0 = float(c[idx] @ lo), float(a[idx] @ lo)
        self.calls += 1
        res = milp(
            -sense * cc if sense > 0 else cc,
            constraints=LinearConstraint(aa[None, :], lb - a0, ub - a0),
            integrality=np.ones(len(idx)),
            bounds=Bounds(np.zeros(len(idx)), n.astype(float)),
            options={"presolve": True},
        )
        if res.status == 2:  # infeasible
            return -INF if sense > 0 else INF
        if res.status != 0:
            raise RuntimeError(f"milp status {res.status}: {res.message}")
        val = float(cc @ np.round(res.x)) + c0
        return val

    def intervals(self, w: np.ndarray, w2: np.ndarray, thr: np.ndarray) -> list[tuple[float, float]] | None:
        """(L_k, U_k] for every threshold, None as soon as one is empty."""
        idx = np.flatnonzero((w != 0) | (w2 != 0))
        ymin, ymax = self.box.extremes(w)
        zmin, zmax = self.box.extremes(w2)
        out = []
        for t in thr:
            if t <= ymin:  # always reached
                out.append((-INF, zmin))
                continue
            if t > ymax:  # never reached
                out.append((zmax, INF))
                continue
            u = self._opt(w2, w, t, INF, idx, -1)  # min w2.x s.t. w.x >= t
            l = self._opt(w2, w, -INF, t - 1, idx, +1)  # max w2.x s.t. w.x <= t - 1
            if not l < u:
                return None
            out.append((l, u))
        return out


def pick_thresholds(iv: list[tuple[float, float]], shift: int | None) -> np.ndarray | None:
    """Integer thresholds t'_k in (L_k, U_k]; equally spaced by a power of two if shift is set."""
    if shift is None:
        t = []
        for l, u in iv:
            t.append(u if u < INF else l + 1)
        t = np.array(t, dtype=float)
        # keep the thresholds sorted (they are nested sets, so the bounds allow it)
        return np.maximum.accumulate(t)
    for s in range(shift + 4, -1, -1):  # a coarser spacing is as good as the original
        d = 2**s
        lo = max(l + 1 - k * d for k, (l, u) in enumerate(iv))
        hi = min(u - k * d for k, (l, u) in enumerate(iv))
        if lo <= hi:
            t0 = lo if lo > -INF else (hi if hi < INF else 0)
            return t0 + d * np.arange(len(iv), dtype=float)
    return None


def candidates(v: int, vmax: int) -> list[int]:
    """Values with fewer signed digits than v: zero first, then the nearest ones."""
    if v == 0:
        return []
    d = csd_digits(v)
    sign = 1 if v > 0 else -1
    vals = [u for u in range(1, 2 * vmax + 2) if csd_digits(u) < d]
    vals.sort(key=lambda u: abs(u - abs(v)))
    return [0] + [sign * u for u in vals[:2]]


def simplify_neuron(w, thr, box, shift, log):
    chk = Checker(box)
    vmax = int(np.abs(w).max()) if np.any(w) else 1
    best, best_t = w.copy(), thr.copy()

    def accept(cand):
        iv = chk.intervals(w, cand, thr)
        if iv is None:
            return None
        return pick_thresholds(iv, shift)

    # 1. a common down-scaling
    for alpha in (1 / 8, 1 / 4, 3 / 8, 1 / 2, 5 / 8, 3 / 4, 7 / 8):
        cand = np.round(w * alpha)
        if digits(cand) >= digits(best):
            continue
        t = accept(cand)
        if t is not None:
            best, best_t = cand, t
            break
    # 2. every weight to zero or to fewer digits, least influential first
    order = np.argsort(np.abs(best) * (box.hi - box.lo), kind="stable")
    for i in order:
        if best[i] == 0:
            continue
        for v in candidates(int(best[i]), vmax):
            cand = best.copy()
            cand[i] = v
            t = accept(cand)
            if t is not None:
                best, best_t = cand, t
                break
    return best, best_t, chk.calls


def load(path):
    model = ModelWrapper(path)
    idt = model.get_tensor_datatype(model.graph.input[0].name)
    layers = []
    for node in model.graph.node:
        p = model.get_initializer(node.input[1]).astype(np.float64)
        if node.op_type == "MatMul":
            layers.append(["matmul", p])
        elif node.op_type == "MultiThreshold":
            layers.append(["thresh", np.ceil(p)])
        else:
            raise SystemExit(f"unsupported node {node.op_type}")
    return idt, layers


def reference(layers, x):
    for kind, p in layers:
        if kind == "matmul":
            x = x @ p
        else:
            t = np.broadcast_to(p, (x.shape[1], p.shape[1]))
            x = (x[:, :, None] >= t[None]).sum(axis=2).astype(np.float64)
    return x


def fused_layers(layers):
    out = []
    for kind, p in layers:
        if kind == "matmul":
            out.append(dc.FusedLayer("matmul", p))
        else:
            bits = (p.shape[1]).bit_length()
            out.append(dc.FusedLayer("threshold", p, 0, DataType[f"UINT{bits}"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--neurons", type=int, default=0, help="only the first N neurons per layer (quick look)")
    args = ap.parse_args()
    idt, layers = load(args.model)
    bipolar = idt.get_canonical_name() == "BIPOLAR"
    mw = layers[0][1].shape[0]
    if bipolar:
        box = Box(np.full(mw, -1.0), np.full(mw, 2.0), np.ones(mw))
    else:
        box = Box(np.full(mw, float(idt.min())), np.ones(mw), np.full(mw, float(idt.max() - idt.min())))
    new = [[k, p.copy()] for k, p in layers]
    report = {"model": args.model, "layers": []}
    t_start = time.time()
    for li in range(0, len(layers) - 1, 2):
        w, thr = layers[li][1], layers[li + 1][1]
        mh = w.shape[1]
        thr_c = np.broadcast_to(thr, (mh, thr.shape[1])).copy()
        sh = dc.threshold_shifts(thr_c)
        w2, thr2 = w.copy(), thr_c.copy()
        calls, t0 = 0, time.time()
        todo = range(mh) if not args.neurons else range(min(mh, args.neurons))
        for j in todo:
            s = None if sh is None else int(sh[j])
            wj, tj, c = simplify_neuron(w[:, j].copy(), thr_c[j].copy(), box, s, None)
            w2[:, j], thr2[j] = wj, tj
            calls += c
        new[li][1], new[li + 1][1] = w2, thr2
        rep = dict(
            layer=li // 2, shape=list(w.shape), shift_mode=sh is not None,
            nonzero=[int(np.count_nonzero(w)), int(np.count_nonzero(w2))],
            digits=[digits(w.ravel()), digits(w2.ravel())],
            milp_calls=calls, seconds=round(time.time() - t0, 1),
        )
        report["layers"].append(rep)
        print(json.dumps(rep), flush=True)
        # the next layer sees the counts this layer can reach (from the original weights)
        cmin, cmax = [], []
        for j in range(mh):
            ymin, ymax = box.extremes(w[:, j])
            cmin.append(np.sum(thr_c[j] <= ymin))
            cmax.append(np.sum(thr_c[j] <= ymax))
        cmin, cmax = np.array(cmin, float), np.array(cmax, float)
        box = Box(cmin, np.ones(mh), cmax - cmin)

    # bit-exact check of the whole network on random inputs (the integer programs are the proof)
    rng = np.random.default_rng(0)
    n = 200_000
    if bipolar:
        x = rng.integers(0, 2, (n, mw)) * 2.0 - 1
    else:
        x = rng.integers(idt.min(), idt.max() + 1, (n, mw)).astype(np.float64)
    same = bool(np.array_equal(reference(layers, x), reference(new, x)))
    report["random_check"] = {"inputs": n, "identical": same}
    print("identical on", n, "random inputs:", same, flush=True)

    # solver cost of every MatMul alone and of the fused network
    def mm_cost(w, dt):
        return dc.da_cost_estimate(w, dt)["da_cost"]

    dts = [idt] + [DataType[f"UINT{layers[i][1].shape[1].bit_length()}"] for i in range(1, len(layers), 2)]
    per = []
    for k, li in enumerate(range(0, len(layers), 2)):
        if bipolar and k == 0:
            dt = DataType["BIPOLAR"]
        else:
            dt = dts[k]
        per.append([mm_cost(layers[li][1], dt), mm_cost(new[li][1], dt)])
    report["matmul_cost"] = per
    fi = fused_layers(layers)
    fn = fused_layers(new)
    a = dc.fused_cost_estimate(fi, idt, mw)
    dc.clear_da_solution_cache()
    b = dc.fused_cost_estimate(fn, idt, mw)
    report["fused"] = {"before": a, "after": b}
    report["seconds"] = round(time.time() - t_start, 1)
    print("matmul cost before/after:", per, flush=True)
    print("fused cost", a["da_cost"], "->", b["da_cost"], f"({b['da_cost'] / a['da_cost'] - 1:+.1%})", a["act_modes"], b["act_modes"], flush=True)
    np.savez(args.out.replace(".json", ".npz"), *[p for _, p in new])
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()

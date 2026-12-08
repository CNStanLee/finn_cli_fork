"""Solver cost of LeNet-5's layers as unrolled adder graphs (random Gaussian weights, magnitude pruning).
usage: lenet_est.py [WBITS] [ABITS]"""
import sys
import time
import numpy as np
from finn.custom_op.fpgadataflow.rtl import da_codegen as dc

wb = int(sys.argv[1]) if len(sys.argv) > 1 else 4
ab = int(sys.argv[2]) if len(sys.argv) > 2 else 4
ak = dc._import_alkaid()
rng = np.random.default_rng(0)
LAYERS = (("conv1 5x5, 1->6", 25, 6, 8), ("conv2 5x5, 6->16", 150, 16, ab), ("fc1", 400, 120, ab), ("fc2", 120, 84, ab), ("fc3", 84, 10, ab))
for sp in (0.75, 0.9):
    total = 0
    for name, mw, mh, ibits in LAYERS:
        w = rng.normal(size=(mw, mh))
        w = np.clip(np.round(w / np.abs(w).max() * (2 ** (wb - 1) - 1) * 1.5), -(2 ** (wb - 1) - 1), 2 ** (wb - 1) - 1)
        keep = int(round(w.size * (1 - sp)))
        thr = np.sort(np.abs(rng.normal(size=w.size) * 1e-3 + np.abs(w).ravel()))[-keep]
        w[np.abs(w) + 0 < thr] = 0
        nz = int((w != 0).sum())
        t0 = time.time()
        inp = ak["FVArray"].from_kif(np.zeros(mw, int), np.full(mw, ibits), np.zeros(mw, int), ak["HWConfig"](1, 1, -1), 0.0,
                                     {"hard_dc": 2, "search_all_decompose_dc": True})
        comb = ak["trace"](inp, inp @ w.astype(np.float32))
        comb = ak["add_surrogate"](ak["dead_code_elimin"](ak["fuse_ternary_adders"](comb)), _skip_op8_cost=True)
        total += comb.cost
        print(f"sparsity {sp:.2f} W{wb}A{ab} {name:18s} {mw:4d}x{mh:<4d} nonzeros {nz:5d} cost {comb.cost:8.0f} depth {comb.latency[1]:5.1f} solve {time.time() - t0:5.1f}s", flush=True)
    print(f"sparsity {sp:.2f} total cost {total:.0f}")

# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X57 (2026-12-22): the selection of FlowSparse (UnrollFusedSegments.choose, branch feature/fusion-aware-unroll) against an exhaustive search on 20,000 random chains
of one to eight layers, and how often a rule that decides layer by layer misses the optimum. Costs uniform as in tests/fpgadataflow/test_fuse_unrolled_layers.py;
one layer in ten has no adder graph (above the limit of the solver).
usage: PYTHONPATH=<worktree fusion-dse>/src python random_chains.py [chains] [seed]"""
import itertools
import sys

import numpy as np
from finn.transformation.fpgadataflow.fuse_unrolled_layers import UnrollFusedSegments, _Stage

n, seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20000, int(sys.argv[2]) if len(sys.argv) > 2 else 0
rng = np.random.default_rng(seed)


def cost(chain, form):
    c, open_ = 0.0, False
    for i, (s, u) in enumerate(zip(chain, form)):
        if u:
            c += s.fused + (0 if open_ else s.in_bits)
        else:
            c += s.folded + (chain[i - 1].out_bits if open_ else 0)
        open_ = u
    return c + (chain[-1].out_bits if open_ else 0)


wrong = miss = 0
extra = []
for _ in range(n):
    L = int(rng.integers(1, 9)); bits = rng.integers(10, 300, L + 1)
    chain = [_Stage([], folded=float(rng.uniform(100, 2000)), fused=float("inf") if rng.random() < .1 else float(rng.uniform(100, 2000)), in_bits=int(bits[i]), out_bits=int(bits[i + 1])) for i in range(L)]
    best = min(cost(chain, f) for f in itertools.product([False, True], repeat=L))
    form, c = UnrollFusedSegments.choose(chain)
    wrong += abs(c - best) > 1e-6 or abs(cost(chain, form) - best) > 1e-6
    single = cost(chain, [s.in_bits + s.fused + s.out_bits < s.folded for s in chain])  # every layer with its activation, both of its streams counted
    miss += single > best + 1e-6; extra.append(single / best - 1)
print(f"{n} chains, seed {seed}: {wrong} differ from the exhaustive search; layer by layer misses the optimum in {miss} ({100 * miss / n:.1f}%), on average {100 * np.mean(extra):.1f}% more cost, at most {100 * max(extra):.0f}%")

# Copyright (C) 2026, Changhong Li
"""Sparse-loop baselines for the RISC-V offload (X12, 2026-12-16): the integer network of kernels/NET/dense.h as CSR
loops over its nonzero weights, in place of the dense loops. Written as another dense.h whose function keeps the name
dense_fn, so that run_rv.sh measures it like the dense kernel, next to the unchanged adder graph of the same network.

  csr    textbook CSR: row pointers (uint16), column indices (uint8), values (int8), indexed inner loop
  csrp   the same arrays walked by pointers, the column stored as a byte offset into the activations (uint8, so that
         no shift is needed per nonzero), the row length (uint8) instead of row pointers, a do-while inner loop

usage: emit_csr.py KERNELS_DIR NET csr|csrp   -> KERNELS_DIR/NET_<variant>/ (other files linked from NET)"""
import os
import re
import sys

import numpy as np

root, net, variant = sys.argv[1:4]
src = open(f"{root}/{net}/dense.h").read()


def arr(name):
    m = re.search(rf"static const int\d+_t {name}((?:\[\d+\])+) = (.*?);\n", src, re.S)
    if not m:
        return None
    shape = [int(x) for x in re.findall(r"\[(\d+)\]", m.group(1))]
    return np.array([int(x) for x in re.findall(r"-?\d+", m.group(2))], dtype=np.int64).reshape(shape)


def c_array(ctype, name, v):
    return f"static const {ctype} {name}[{len(v)}] = {{{','.join(map(str, v))}}};"


W, B, T = [], [], []
while (w := arr(f"W{len(W)}")) is not None:
    W.append(w)
    B.append(arr(f"B{len(B)}"))
    T.append(arr(f"T{len(T)}"))
IT = arr("IT")
# base shift and saturation bound of every hidden layer, as dense_fn has them
shifts = [int(x) for x in re.findall(r"int sh = (\d+) \+ T\d+\[r\]", src)]
his = [int(x) for x in re.findall(r"int32_t hi = (\d+) >> T\d+\[r\]", src)]
n = len(W)
assert len(shifts) == len(his) == n - 1, (shifts, his, n)
nnz = sum(int(np.count_nonzero(w)) for w in W)
L = [f"// {net}: CSR ({variant}) integer network, {nnz} nonzero of {sum(w.size for w in W)} weights", "#pragma once", "#include <stdint.h>"]
assert variant == "mac"
# straight-line sparse code: one multiply-accumulate per nonzero weight, no loops, no index; the compiler may strength-reduce
L.append(c_array("int8_t", "IT", IT))
L.append("static inline void dense_fn(const int32_t *in, int32_t *out) {")
ni = len(IT)
for c in range(ni):
    if np.any(W[0][:, c]):
        L.append(f"  const int32_t a0_{c} = " + (f"(in[{c}] >> {IT[c]}) << {IT[c]};" if IT[c] else f"in[{c}];"))
for i, w in enumerate(W):
    for r in range(w.shape[0]):
        if i < n - 1 and not np.any(W[i + 1][:, r]):
            continue
        terms = "".join(f" {'+' if v > 0 else '-'} " + (f"a{i}_{c}" if abs(v) == 1 else f"{abs(v)} * a{i}_{c}") for c, v in enumerate(w[r]) if v)
        if i == n - 1:
            L.append(f"  out[{r}] = {B[i][r]}{terms};")
        else:
            sh = int(shifts[i] + T[i][r]); hi = int(his[i]) >> int(T[i][r])
            L.append(f"  const int32_t s{i}_{r} = {B[i][r]}{terms};")
            L.append(f"  const int32_t q{i}_{r} = (s{i}_{r} + {1 << (sh - 1)}) >> {sh};")
            L.append(f"  const int32_t a{i + 1}_{r} = (q{i}_{r} < 0 ? 0 : (q{i}_{r} > {hi} ? {hi} : q{i}_{r})) << {int(T[i][r])};")
L.append("}")
out = f"{root}/{net}_{variant}"
os.makedirs(out, exist_ok=True)
open(f"{out}/dense.h", "w").write("\n".join(L) + "\n")
for f in ("da_native32.h", "vectors.bin"):
    if not os.path.lexists(f"{out}/{f}"):
        os.symlink(f"../{net}/{f}", f"{out}/{f}")
print(out, "nonzeros", nnz, "layers", [w.shape for w in W], "max row", max(int(np.count_nonzero(w, axis=1).max()) for w in W))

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
for i, w in enumerate(W):
    cols = [np.nonzero(r)[0] for r in w]
    val = np.concatenate([r[c] for r, c in zip(w, cols)])
    col = np.concatenate(cols)
    L.append(c_array("int8_t", f"V{i}", val))
    L.append(c_array("int32_t", f"B{i}", B[i]))
    if T[i] is not None:
        L.append(c_array("int8_t", f"T{i}", T[i]))
    if variant == "csr":
        L.append(c_array("uint8_t" if col.max() < 256 else "uint16_t", f"C{i}", col))
        L.append(c_array("uint16_t", f"P{i}", np.concatenate([[0], np.cumsum([len(c) for c in cols])])))
    else:
        ct = "uint8_t" if (4 * col).max() < 256 else "uint16_t"
        L.append(c_array(ct, f"C{i}", 4 * col))
        nt = "uint8_t" if max(len(c) for c in cols) < 256 else "uint16_t"
        L.append(c_array(nt, f"N{i}", [len(c) for c in cols]))
L.append(c_array("int8_t", "IT", IT))
L.append("static inline void dense_fn(const int32_t *in, int32_t *out) {")
ni = len(IT)
if ni > 255 and not np.any(IT):  # many inputs, none trimmed: no copy, a sparse kernel reads only what it needs
    L.append("  const int32_t *a0 = in;")
else:
    L.append(f"  int32_t a0[{ni}];")
    L.append(f"  for (int j = 0; j < {ni}; j++) a0[j] = (in[j] >> IT[j]) << IT[j];")
for i, w in enumerate(W):
    rows = w.shape[0]
    last = i == n - 1
    L.append("  {")
    if not last:
        L[-1] = f"  int32_t a{i + 1}[{rows}];\n  {{"
    if variant == "csrp":
        L.append(f"  const int8_t *v = V{i}; const {"uint8_t" if 4 * int(np.nonzero(w)[1].max()) < 256 else "uint16_t"} *c = C{i};")
    L.append(f"  for (int r = 0; r < {rows}; r++) {{")
    L.append(f"    int32_t s = B{i}[r];")
    if variant == "csr":
        L.append(f"    for (int k = P{i}[r]; k < P{i}[r + 1]; k++) s += (int32_t)V{i}[k] * a{i}[C{i}[k]];")
    else:
        L.append(f"    int k = N{i}[r];")
        L.append(f"    if (k) do {{ s += (int32_t)*v++ * *(const int32_t *)((const char *)a{i} + *c++); }} while (--k);")
    if last:
        L.append("    out[r] = s;")
    else:
        L.append(f"    int sh = {shifts[i]} + T{i}[r];")
        L.append(f"    int32_t q = (s + (1 << (sh - 1))) >> sh; int32_t hi = {his[i]} >> T{i}[r];")
        L.append(f"    a{i + 1}[r] = (q < 0 ? 0 : (q > hi ? hi : q)) << T{i}[r];")
    L.append("  }\n  }")
L.append("}")
out = f"{root}/{net}_{variant}"
os.makedirs(out, exist_ok=True)
open(f"{out}/dense.h", "w").write("\n".join(L) + "\n")
for f in ("da_native32.h", "vectors.bin"):
    if not os.path.lexists(f"{out}/{f}"):
        os.symlink(f"../{net}/{f}", f"{out}/{f}")
print(out, "nonzeros", nnz, "layers", [w.shape for w in W], "max row", max(int(np.count_nonzero(w, axis=1).max()) for w in W))

# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Emit the da4ml adder graph (alkaid CombLogic, model/comb.json.gz written by make_kernels.py) as plain C with native
integers, for the CPU offload experiment (HiPEAC, 2026-12-08). Clava cannot parse the Vitis ap_fixed C++ that alkaid
emits, so the same graph is written as int64 arithmetic: every value is held scaled by 2**F, F being the largest
number of fractional bits in the graph, which makes every operation of the graph exact. Each line mirrors one
operation of alkaid's reference interpreter (CombLogic.exec_op): negation, input copy, shifted add/sub, signed
shifted sum, relu and quantize (truncation, wrap-around), constant addition and definition, MSB multiplexer.

usage: python emit_c.py NET_DIR [--int32]   (writes NET_DIR/da_native.h, or da_native32.h with --int32, with
       static inline void da_fn(const int32_t*, int32_t*)); --int32 holds the scaled values in int32_t (RV32 targets),
       which is exact as long as no value needs more than 31 bits (checked against the integer network by bench.cc)
"""
import sys
from pathlib import Path

from alkaid.types import CombLogic

d = Path(sys.argv[1])
I32 = "--int32" in sys.argv
T, LL = ("int32_t", "") if I32 else ("int64_t", "LL")
comb = CombLogic.load(d / "da/model/comb.json.gz")
ops = comb.ops
used = {op.opcode for op in ops}
assert used <= {-2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 11}, f"opcodes not handled: {used}"

kif = [op.qint.kif for op in ops]
F = max([max(0, k.fractional) for k in kif] + [op.data[1] for op in ops if op.opcode == 4] + [0])
ik, ii, iff = comb.inp_kifs
F = max(F, max(int(f) for f in iff))
TABLES = []  # opcode 8 (lookup table): one constant array per operation, indexed by the operand (copy of emit_c.py, 2026-12-16)


def shl(e, s):
    return e if s == 0 else (f"({e} << {s})" if s > 0 else f"({e} >> {-s})")


def wrap(e, k, i, f):
    """alkaid _quantize with TRN: floor to 2**-f, wrap into k+i+f bits (two's complement if k), back to scale F."""
    b = int(k) + i + f
    q = shl(e, f - F)                                  # floor(v * 2**f): arithmetic right shift
    bias = (1 << (b - 1)) * int(k) if b > 0 else 0
    if b <= 0:
        return "0"
    w = f"((({q}) + {bias}{LL}) & {(1 << b) - 1}{LL}) - {bias}{LL}" if bias else f"(({q}) & {(1 << b) - 1}{LL})"
    return shl(f"({w})", F - f)


L = [f"// da4ml adder graph of {d.name} as native C: {len(ops)} operations, values scaled by 2^{F}",
     "#pragma once", "#include <stdint.h>",
     f"static inline void da_fn(const int32_t *in, int32_t *out) {{"]
for n, op in enumerate(ops):
    a = op.addr
    k, i, f = kif[n]
    c = op.opcode
    if c == -2:
        e = f"-v{a[0]}"
    elif c == -1:
        j = op.data[0]
        x = wrap(f"(({T})in[{j}] << {F})", ik[j], ii[j], iff[j])   # inputs quantized to their own k, i, f
        e = shl(f"({x})", int(comb.inp_shifts[j]))
    elif c in (0, 1):
        e = f"v{a[0]} {'+' if c == 0 else '-'} {shl(f'v{a[1]}', op.data[0])}"
    elif c == 11:
        terms = [(addr, bool(op.data[2 * t]), op.data[2 * t + 1]) for t, addr in enumerate(a)]
        e = " ".join(("+ " if p else "- ") + shl(f"v{ad}", s) for ad, p, s in terms)
    elif c == 2:
        e = f"(v{a[0]} > 0 ? v{a[0]} : 0)"
        e = shl(shl(f"({e})", f - F), F - f)            # floor to f fractional bits
        e = f"(({e}) & {(1 << (i + F)) - 1}{LL})" if i + F > 0 else "0"   # v % 2**i (v >= 0)
    elif c == 3:
        e = wrap(shl(f"v{a[0]}", op.data[0]), k, i, f)
    elif c == 4:
        e = f"v{a[0]} + {op.data[0]}{LL} * {1 << (F - op.data[1])}{LL}"
    elif c == 5:
        e = f"{op.data[0]}{LL} * {1 << (F - f)}{LL}"
    elif c == 6:
        t, fl, cid = a
        kk, ki, kf = kif[cid]
        cond = f"v{cid} < 0" if ops[cid].qint.min < 0 else f"v{cid} >= {1 << (ki - 1 + F)}{LL}"
        e = wrap(f"({cond} ? v{t} : {shl(f'v{fl}', op.data[0])})", k, i, f)
    elif c == 8:
        q = ops[a[0]].qint
        cnt = int(round((q.max - q.min) / q.step)) + 1
        vals = [float(comb.lookup_tables[op.data[0]].lookup(q.min + t * q.step, q)) * 2.0**F for t in range(cnt)]
        assert all(v == int(v) for v in vals)
        lo, sh = q.min * 2.0**F, q.step * 2.0**F
        assert lo == int(lo) and sh == int(sh) and int(sh) & (int(sh) - 1) == 0
        big = max(abs(int(v)) for v in vals)
        ct = "int8_t" if big < 128 else "int16_t" if big < 32768 else "int32_t"
        TABLES.append(f"static const {ct} LT{n}[{cnt}] = {{{','.join(str(int(v)) for v in vals)}}};")
        e = f"LT{n}[(v{a[0]} - {int(lo)}) >> {int(sh).bit_length() - 1}]"
    L.append(f"  const {T} v{n} = {e};")
for j, (idx, s, neg) in enumerate(zip(comb.out_idxs, comb.out_shifts, comb.out_negs)):
    e = "0" if idx < 0 else shl(f"v{idx}", int(s) - F)
    L.append(f"  out[{j}] = (int32_t)({'-' if neg else ''}{e});")
L.append("}")
out = d / ("da_native32.h" if I32 else "da_native.h")
out.write_text("\n".join(L[:3] + TABLES + L[3:]) + "\n")
print(f"{out}: {len(ops)} ops, F = {F}, {T}, opcodes {sorted(used)}")

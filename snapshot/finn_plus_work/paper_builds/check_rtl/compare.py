# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""compare.py <out.txt> <ref.mem>: bitwise comparison of the simulated scores with the reference, frame by frame."""
import struct
import sys

out, inp, last = [], [], []
for line in open(sys.argv[1]):
    p = line.split()
    if p and p[0] == "IN":
        inp.append(int(p[2]))
    elif len(p) == 3 and p[0].isdigit():
        out.append(int(p[2], 16)); last.append(int(p[1]))
ref = [int(x, 16) for x in open(sys.argv[2]).read().split()]
f = lambda v: struct.unpack("<f", struct.pack("<I", v))[0]
bad = [i for i, (a, b) in enumerate(zip(out, ref)) if a != b]
print(f"outputs {len(out)} of {len(ref)}, bitwise mismatches {len(bad)}, frames in at {inp}, frames out at {last[99::100]}")
for k in range(len(out) // 100):
    a, b = [f(v) for v in out[100 * k : 100 * k + 100]], [f(v) for v in ref[100 * k : 100 * k + 100]]
    print(f"  frame {k}: class {a.index(max(a))} (reference {b.index(max(b))}), largest difference {max(abs(x - y) for x, y in zip(a, b)):.6g}")
print("RESULT", "PASS" if out and len(out) == len(ref) and not bad else "FAIL")

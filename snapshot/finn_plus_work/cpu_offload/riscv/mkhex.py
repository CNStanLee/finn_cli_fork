# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""fw.bin -> one 32-bit little-endian word per line for $readmemh. usage: python mkhex.py BIN OUT [BYTES]"""
import sys

b = open(sys.argv[1], "rb").read()
if len(sys.argv) > 3:
    b = b[:int(sys.argv[3], 0)]
b += b"\0" * (-len(b) % 4)
open(sys.argv[2], "w").write("".join(f"{int.from_bytes(b[i:i + 4], 'little'):08x}\n" for i in range(0, len(b), 4)))
print(f"{sys.argv[2]}: {len(b) // 4} words")

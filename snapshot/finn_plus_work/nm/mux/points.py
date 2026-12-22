"""All points of the comparison (see mux_exp.py). usage: points.py -> points.txt: name engine MW MH WBITS N M LANES PE reorder"""
L = []
S0 = {2: 16, 4: 8}  # trained stride of nm/x1a: weights that fit into 36 bits, a divisor of 256
# A: 256 x 64 in 64 cycles, all ratios; time at the trained stride, space at three widths of the input word
for wb in (2, 4):
    for n, m in ((1, 4), (2, 4), (1, 8), (2, 8), (1, 16)):
        slots = 256 * 64 * n // m // 64; l = S0[wb]; L.append((f"A_w{wb}_{n}of{m}_time", "time", 256, 64, wb, n, m, l, slots // l, 0))
        for l in (16, 32, 64): L.append((f"A_w{wb}_{n}of{m}_space{l}", "space", 256, 64, wb, n, m, l, slots * m // (n * l), 0))
        if (n, m) in ((1, 4), (2, 4)): l = S0[wb]; L.append((f"A_w{wb}_{n}of{m}_conv", "time", 256, 64, wb, n, m, l, slots // l, 1))  # conventional mask, reordered
# B: 1:4 over the size of the layer at the same number of dense multipliers; time at the trained stride (nm/sizes, x1c) and with the lanes that the compiler
# may choose once it reorders, space at two widths of the input word
ST = {2: {256: 16, 1024: 16, 2304: 18, 4608: 18}, 4: {256: 8, 1024: 8, 2304: 9, 4608: 9}}
FREE = {2: {256: (32,), 1024: (32, 64), 2304: (72,), 4608: (72, 144)}, 4: {256: (16, 32), 1024: (32, 64), 2304: (72,), 4608: (72, 144)}}
for wb in (2, 4):
    for mw, mh in ((256, 256), (1024, 256), (2304, 256), (4608, 512)):
        s = ST[wb][mw]; slots = 72 if mw % 9 == 0 else 64
        if mw == 2304: L.append((f"B_w{wb}_{mw}x{mh}_time", "time", mw, mh, wb, 1, 4, s, slots // s, 0))
        for l in FREE[wb][mw]: L.append((f"B_w{wb}_{mw}x{mh}_free{l}", "time", mw, mh, wb, 1, 4, l, max(1, slots // l), s))
        for l in ((24, 72) if slots == 72 else (16, 64)):
            if slots * 4 % l == 0: L.append((f"B_w{wb}_{mw}x{mh}_space{l}", "space", mw, mh, wb, 1, 4, l, slots * 4 // l, 0))
open("points.txt", "w").write("\n".join(" ".join(map(str, x)) for x in L) + "\n"); print(len(L))

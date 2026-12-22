import sys
R = sys.argv[1] + "/"
F = "src/finn/custom_op/fpgadataflow/"


def edit(path, pairs):
    s = open(R + path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old)
        s = s.replace(old, new)
    open(R + path, "w").write(s)


s = open(R + F + "rtl/da_codegen.py").read()
i = s.index("# LUTs per bit of the adders of a fused graph")
j = s.index("FUSED_LUT_PER_BIT = {2: (5, 0.5, 1.0), 3: (3, 0.7, 1.3)}\n")
k = j + len("FUSED_LUT_PER_BIT = {2: (5, 0.5, 1.0), 3: (3, 0.7, 1.3)}\n")
s = s[:i] + '''# LUTs per bit of the adders of a fused graph, see :func:`adder_graph_luts`: for two and three
# operands (widest adder, LUTs per bit) in steps. The smallest adders share LUTs with the logic
# around them, wide ones are carry chains, three operands of 4 to 8 bits are added in LUTs
# without one. Calibrated with 20 fused cores after place and route: classifiers for JSC and
# UNSW-NB15 (0.3k to 6.5k LUTs, uniform and per-weight bit widths) and four 576 x 64
# convolution kernels of a ResNet-18 (24k to 27k LUTs). The estimate is 0.91 to 1.23 of the
# measured LUTs, up to 1.39 for the five cores below 650 LUTs; alkaid's cost is 0.82 to 1.74.
FUSED_LUT_PER_BIT = {
    2: ((5, 0.5), (math.inf, 1.0)),
    3: ((3, 0.8), (8, 1.7), (math.inf, 1.2)),
}
# A comparison with a constant, of which only the sign is used: 0.7 LUTs for 6 bits, 1.8 for 10
FUSED_LUT_PER_COMPARED_BIT = 0.15
''' + s[k:]
open(R + F + "rtl/da_codegen.py", "w").write(s)
edit(F + "rtl/da_codegen.py", [(
'''    An adder counts the bits from the first position where two operands overlap up to its
    result, with the LUTs per bit of :data:`FUSED_LUT_PER_BIT`. Everything else in the graph is
    absorbed by the adders around it.
''',
'''    An adder counts the bits from the first position where two operands overlap up to its
    result, with the LUTs per bit of :data:`FUSED_LUT_PER_BIT`, a comparison with a threshold
    those of :data:`FUSED_LUT_PER_COMPARED_BIT`. Everything else in the graph is absorbed by
    the adders around it.
'''), (
'''    luts = 0.0
    for i, (op, references) in enumerate(zip(comb.ops, comb.ref_count)):
''',
'''    comparisons = _comparisons(comb)
    luts = 0.0
    for i, (op, references) in enumerate(zip(comb.ops, comb.ref_count, strict=True)):
'''), (
'''        narrow, few, many = FUSED_LUT_PER_BIT[operands]
        luts += bits * (few if bits <= narrow else many)
''',
'''        if i in comparisons:
            luts += bits * FUSED_LUT_PER_COMPARED_BIT
        else:
            steps = FUSED_LUT_PER_BIT[operands]
            luts += bits * next(per_bit for widest, per_bit in steps if bits <= widest)
''')])
s = open(R + F + "rtl/da_codegen.py").read()
print("math imported:", "\nimport math\n" in s)
if "\nimport math\n" not in s:
    n = s.index("\nimport ")
    s = s[:n] + "\nimport math" + s[n:]
    open(R + F + "rtl/da_codegen.py", "w").write(s)

edit(F + "rtl/matrixvectoractivation_rtl.py", [(
'''# bit, a larger one a LUT per partial product bit and an adder. Fitted to 42 units with LUT
# multipliers, 32 of 2 and 4 bits alone (xczu7ev, 5 ns) and ten of 3 bits in a placed
# ResNet-18 (xcu55c), which the estimate matches within 18 %.
''',
'''# bit, a larger one a LUT per partial product bit and an adder. Regrouped rows have longer
# indices and more banks. Fitted to 42 units with LUT multipliers, 32 of 2 and 4 bits alone
# (xczu7ev, 5 ns) and ten of 3 bits in a placed ResNet-18 (xcu55c), which the estimate matches
# within 20 %.
'''), (
'''SFCSR_LUT_PER_MULTIPLIER = 10
''', '''SFCSR_LUT_PER_MULTIPLIER = 10
SFCSR_LUT_PER_REGROUPED_MULTIPLIER = 2.5
''')])
s = open(R + F + "rtl/matrixvectoractivation_rtl.py").read()
old = "        if self._sfcsr_regroup():\n            # accumulator, and instead of the queue"
assert s.count(old) == 1
s = s.replace(old, "        if self._sfcsr_regroup():\n            mult_luts += p * q * SFCSR_LUT_PER_REGROUPED_MULTIPLIER\n            # accumulator, and instead of the queue")
open(R + F + "rtl/matrixvectoractivation_rtl.py", "w").write(s)

T = "tests/fpgadataflow/"
edit(T + "test_da_codegen.py", [(
'''    text = "".join(core.files.values())
    expected = 0.0
    for kind, values in re.findall(r"fused_(shift_adder|ternary_adder) #\\(([-0-9,]+)\\) op_", text):
        p = [int(v) for v in values.split(",")]
        if kind == "shift_adder":
            shift = p[6]
            top = max(p[0] + max(-shift, 0), p[1] + max(shift, 0))
            width = max(0, min(top - abs(shift), p[4]))
            expected += width * (0.5 if width <= 5 else 1.0)
        else:
            width = max(1, p[12] - sorted([p[3], p[7], p[11]])[1])
            expected += width * (0.7 if width <= 3 else 1.3)
    assert expected > 0
''',
'''    expected, compared = 0.0, 0
    # the signals are numbered anew in every module
    for module in "".join(core.files.values()).split("endmodule"):
        for kind, values, operands, name in re.findall(
            r"fused_(shift_adder|ternary_adder) #\\(([-0-9,]+)\\) op_\\d+ \\((.*),(v\\d+)\\[\\d+:0\\]\\);",
            module,
        ):
            p = [int(v) for v in values.split(",")]
            if kind == "ternary_adder":
                width = max(1, p[12] - sorted([p[3], p[7], p[11]])[1])
                expected += width * (0.8 if width <= 3 else 1.7 if width <= 8 else 1.2)
                continue
            shift, top = p[6], p[4] - 1
            last = max(p[0] + max(-shift, 0), p[1] + max(shift, 0))
            width = max(0, min(last - abs(shift), p[4]))
            uses = set(re.findall(rf"\\b{name}(\\[[\\d:]+\\])", module)) - {f"[{top}:0]"}
            if "'b" in operands and uses == {f"[{top}:{top}]"}:
                expected += width * 0.15
                compared += 1
            else:
                expected += width * (0.5 if width <= 5 else 1.0)
    assert expected > 0 and compared > 0
''')])
s = open(R + "CHANGELOG.md").read()
print("changelog", s.count("which it overestimated by up to 55 %"))

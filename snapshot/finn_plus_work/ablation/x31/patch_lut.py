"""Calibrated LUT estimates of fused adder graphs and of the sparse matrix unit."""
import sys
R = sys.argv[1] + "/"
F = "src/finn/custom_op/fpgadataflow/"


def edit(path, pairs):
    s = open(R + path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old)
        s = s.replace(old, new)
    open(R + path, "w").write(s)


edit(F + "rtl/da_codegen.py", [(
'''DA_LUT_PER_COST_BIT = 1.0
''',
'''DA_LUT_PER_COST_BIT = 1.0

# LUTs per bit of the adders of a fused graph, see :func:`adder_graph_luts`: widest narrow
# adder, LUTs per bit up to this width and beyond, for adders of two and of three operands.
# Small adders share LUTs with each other and with the logic behind them, a wide one is a carry
# chain. Calibrated with 23 fused cores after place and route: classifiers for JSC and
# UNSW-NB15 (0.3k to 6.5k LUTs, uniform and per-weight bit widths) and four 576 x 64
# convolution kernels of a ResNet-18 (24k to 27k LUTs). The estimate is 0.83 to 1.23 of the
# measured LUTs, alkaid's cost 0.82 to 1.74 of those of the 15 cores it is known for.
FUSED_LUT_PER_BIT = {2: (5, 0.5, 1.0), 3: (3, 0.7, 1.3)}
'''), (
'''    cost: float
    """alkaid's cost estimate (active adder result bits) for the graph."""
''',
'''    cost: float
    """alkaid's cost estimate (active adder result bits) for the graph."""
    luts: float
    """LUT estimate from the widths of the adders, see :func:`adder_graph_luts`."""
'''), (
'''def _with_constant_adder_delay(comb: Any) -> Any:
''',
'''def adder_graph_luts(comb: Any) -> float:
    """Estimate the LUTs of a solved graph from the widths of its adders.

    An adder counts the bits from the first position where two operands overlap up to its
    result, with the LUTs per bit of :data:`FUSED_LUT_PER_BIT`. Everything else in the graph is
    absorbed by the adders around it.
    """
    from alkaid.codegen.rtl.verilog.ternary import ternary_layout

    kifs = [op.qint.kif for op in comb.ops]
    widths = [int(sum(kif)) for kif in kifs]
    luts = 0.0
    for i, (op, references) in enumerate(zip(comb.ops, comb.ref_count)):
        if references == 0 or op.opcode not in (0, 1, 4, 11):
            continue
        if op.opcode == 11:
            operands = 3
            pads = sorted(term.pad for term in ternary_layout(comb, i, kifs, widths).terms)
            bits = max(1, widths[i] - pads[1])
        else:
            operands = 2
            a = op.addr[0]
            if op.opcode == 4:
                value, fractional = op.data
                width, shift = int(abs(value)).bit_length(), kifs[a][2] - fractional
            else:
                b = op.addr[1]
                width, shift = widths[b], op.data[0] + kifs[a][2] - kifs[b][2]
            top = max(widths[a] + max(-shift, 0), width + max(shift, 0))
            bits = max(0, min(top - abs(shift), widths[i]))
        narrow, few, many = FUSED_LUT_PER_BIT[operands]
        luts += bits * (few if bits <= narrow else many)
    return float(luts)


def _with_constant_adder_delay(comb: Any) -> Any:
'''), (
'''    comb, modes = _solve_fused(layers, idt, mw, hard_dc, ternary_fuse, True, act_mode)
    return {
        "da_cost": float(comb.cost),
''',
'''    comb, modes = _solve_fused(layers, idt, mw, hard_dc, ternary_fuse, True, act_mode)
    return {
        "da_cost": float(comb.cost),
        "da_luts": adder_graph_luts(comb),
''')])
s = open(R + F + "rtl/da_codegen.py").read()
old = "        cost=float(comb.cost),\n"
print("DACore constructions:", s.count(old))
assert s.count(old) == 1
s = s.replace(old, old + "        luts=adder_graph_luts(comb),\n")
open(R + F + "rtl/da_codegen.py", "w").write(s)

edit(F + "fused_layers.py", [(
'''            "da_cost": ("f", False, 0.0),
''',
'''            "da_cost": ("f", False, 0.0),
            "da_luts": ("f", False, 0.0),
''')])
edit(F + "rtl/fused_layers_rtl.py", [(
'''        self.set_nodeattr("da_cost", core.cost)
''',
'''        self.set_nodeattr("da_cost", core.cost)
        self.set_nodeattr("da_luts", core.luts)
'''), (
'''        """Estimate LUTs: the calibrated cost of the adder graph and the output queue of the
        stream bracket, as for the distributed-arithmetic MVU."""
''',
'''        """Estimate LUTs: those of the adder graph, from the widths of its adders, and the
        output queue of the stream bracket."""
'''), (
'''        da_cost = cast("float", self.get_nodeattr("da_cost"))
        if da_cost > 0:
            return math.ceil(da_cost * DA_LUT_PER_COST_BIT) + queue_luts
''',
'''        da_luts = cast("float", self.get_nodeattr("da_luts"))
        if da_luts > 0:
            return math.ceil(da_luts) + queue_luts
'''), ("    DA_LUT_PER_COST_BIT,\n", "")])
edit("src/finn/transformation/fpgadataflow/fuse_unrolled_layers.py", [(
'''        stage.fused = estimate["da_cost"] * DA_LUT_PER_COST_BIT
''',
'''        stage.fused = estimate["da_luts"]
'''), ("    DA_LUT_PER_COST_BIT,\n", ""), (
'''            "da_cost": float(inst.get_nodeattr("da_cost")),
''',
'''            "da_cost": float(inst.get_nodeattr("da_cost")),
            "da_luts": float(inst.get_nodeattr("da_luts")),
''')])

edit(F + "rtl/matrixvectoractivation_rtl.py", [(
'''# LUT estimate of the sparse MVU core beyond the structure of its datapath: the control
# of the banks, the output queue and the memstream, and per multiplier its pipeline
# and index logic. Fitted to the 14 LUT multiplier runs of ci/cfg/microbenchmark_sparse.yml
# (out-of-context synthesis of the stitched node, xczu7ev, 5 ns), which the estimate then
# matches within 5 %.
SFCSR_LUT_BASE = 200
SFCSR_LUT_PER_MULTIPLIER = 7
''',
'''# LUT estimate of the sparse MVU core beyond the structure of its datapath: the control
# of the banks, the output queue and the memstream, and per multiplier with its share of the
# adder tree the pipeline and index logic. A product of up to six input bits is a LUT per result
# bit, a larger one a LUT per partial product bit and an adder. Fitted to 42 units with LUT
# multipliers, 32 of 2 and 4 bits alone (xczu7ev, 5 ns) and ten of 3 bits in a placed
# ResNet-18 (xcu55c), which the estimate matches within 18 %.
SFCSR_LUT_BASE = 200
SFCSR_LUT_PER_SMALL_MULTIPLIER = 6
SFCSR_LUT_PER_MULTIPLIER = 10
'''), (
'''        # one LUT per partial product bit unless the multipliers are mapped to DSPs
        mult_luts = 0 if self.res_type == "dsp" else p * q * (w * a + SFCSR_LUT_PER_MULTIPLIER)
        addertree_luts = p * (q - 1) * (w + a + 2)
''',
'''        # multipliers and adder tree, unless the multipliers are mapped to DSPs
        if self.res_type == "dsp":
            mult_luts = p * (q - 1) * (w + a + 2)
        elif w + a <= 6:
            mult_luts = p * q * (w + a + SFCSR_LUT_PER_SMALL_MULTIPLIER) + p * (w + a + 2)
        else:
            mult_luts = p * q * (w * a + w + a + SFCSR_LUT_PER_MULTIPLIER) + p * (w + a + 2)
'''), (
'''            SFCSR_LUT_BASE + activation_luts + mult_luts + addertree_luts + acc_luts + weight_luts
''',
'''            SFCSR_LUT_BASE + activation_luts + mult_luts + acc_luts + weight_luts
''')])
print("ok")

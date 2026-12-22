import sys
R = sys.argv[1] + "/"


def edit(path, pairs):
    s = open(R + path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old)
        s = s.replace(old, new)
    open(R + path, "w").write(s)


edit("tests/fpgadataflow/test_mvau_sfcsr.py", [(
'''    SFCSR_LUT_PER_MULTIPLIER,
''', '''    SFCSR_LUT_PER_MULTIPLIER,
    SFCSR_LUT_PER_SMALL_MULTIPLIER,
'''), (
'''    # without the LUTs of the 4 x 4 bit multipliers: one per partial product bit and
    # the share fitted to synthesis results
    assert lut.lut_estimation(PART) - dsp.lut_estimation(PART) == PE * SIMD * (
        4 * 4 + SFCSR_LUT_PER_MULTIPLIER
    )
''',
'''    # with DSPs only the adder tree is left of the 4 x 4 bit multipliers, which take a LUT
    # per partial product bit, their adder and the share fitted to synthesis results
    adder_tree = PE * (SIMD - 1) * 10
    assert lut.lut_estimation(PART) - dsp.lut_estimation(PART) == (
        PE * SIMD * (4 * 4 + 8 + SFCSR_LUT_PER_MULTIPLIER) + PE * 10 - adder_tree
    )
'''), (
'''@pytest.mark.fpgadataflow
def test_sfcsr_regroup_resource_estimates(''',
'''@pytest.mark.fpgadataflow
def test_sfcsr_small_products_are_single_luts(finn_test_seed: int) -> None:
    """Products of up to six input bits are a LUT per result bit in the estimate."""
    weights = np.clip(sparse_weights(finn_test_seed), -3, 3)

    def estimate(idt: str) -> int:
        model, inst = make_mvau(
            weights, resType="lut", ram_style="block", weightDataType="INT3", inputDataType=idt
        )
        inst.prepare_sfcsr(model)
        depth, _, block = inst._sfcsr_activation_memory()
        assert not block
        bits = DataType[idt].bitwidth()
        memory = PE * SIMD * bits * (1 if depth <= 64 else 2 * depth // 64)
        return inst.lut_estimation(PART) - memory

    small = PE * SIMD * (6 + SFCSR_LUT_PER_SMALL_MULTIPLIER) + PE * 8
    large = PE * SIMD * (3 * 4 + 7 + SFCSR_LUT_PER_MULTIPLIER) + PE * 9
    assert estimate("UINT4") - estimate("UINT3") == large - small


@pytest.mark.fpgadataflow
def test_sfcsr_regroup_resource_estimates(''')])

p = R + "tests/fpgadataflow/test_da_codegen.py"
s = open(p).read()
s += '''

@pytest.mark.parametrize("bits,levels", [(3, 7), (4, 15)])
def test_adder_graph_luts_follow_the_adder_widths(bits, levels):
    """The LUT estimate of a fused graph counts the widths that its Verilog has."""
    rng = np.random.default_rng(bits)
    W = random_matrix(rng, (24, 12), 4) * (rng.random((24, 12)) < 0.4)
    steps = np.arange(1, levels + 1) * 8 - 40
    layers = [
        FusedLayer("matmul", W.astype(np.float32)),
        FusedLayer("threshold", np.tile(steps, (12, 1)), 0, DataType[f"UINT{bits}"]),
    ]
    core = build_fused_core(
        layers, DataType["UINT4"], DataType[f"UINT{bits}"], 24, "fused", clk_ns=5.0
    )
    text = "".join(core.files.values())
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
    assert core.luts == pytest.approx(expected)
    estimate = fused_cost_estimate(layers, DataType["UINT4"], 24)
    assert estimate["da_luts"] == pytest.approx(core.luts)
'''
open(p, "w").write(s)

p = R + "CHANGELOG.md"
s = open(p).read()
i = s.index("### Changed\n") + len("### Changed\n")
s = s[:i] + ("- **LUT estimates of fused adder graphs and of the sparse MVU**: a fused graph is estimated from the widths of its adders (`da_luts`, `adder_graph_luts`) instead of alkaid's cost, which was "
     "0.82 to 1.74 of the placed LUTs, and the sparse MVU with a LUT per result bit for products of up to six input bits, which it overestimated by up to 55 %. Both decide between folded and "
     "unrolled layers at a given `target_fps`\n") + s[i:]
open(p, "w").write(s)

import sys
R = sys.argv[1] + "/tests/fpgadataflow/"
def edit(path, pairs):
    s = open(R + path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old)
        s = s.replace(old, new)
    open(R + path, "w").write(s)
edit("test_da_codegen.py", [
    ('''        layers, DataType["UINT4"], DataType[f"UINT{bits}"], 24, "fused", clk_ns=5.0
    )
''', '''        layers,
        DataType["UINT4"],
        DataType[f"UINT{bits}"],
        24,
        "fused",
        clk_ns=5.0,
        act_mode="compare",
    )
'''),
    ('''    estimate = fused_cost_estimate(layers, DataType["UINT4"], 24)
''', '''    estimate = fused_cost_estimate(layers, DataType["UINT4"], 24, act_mode="compare")
''')])
edit("test_mvau_sfcsr.py", [
    ('''    # 4 output words in a few banks of 16 bit results: distributed RAM instead of the queue
''', '''    # 4 output words in a few banks of 16 bit results: distributed RAM instead of the queue,
    # and longer indices at every multiplier
'''),
    ('''    assert 0 < difference <= PE * 16
''', '''    multipliers = PE * SIMD * SFCSR_LUT_PER_REGROUPED_MULTIPLIER
    assert multipliers < difference <= multipliers + PE * 16
'''),
    ('''    SFCSR_LUT_PER_MULTIPLIER,
    SFCSR_LUT_PER_SMALL_MULTIPLIER,
''', '''    SFCSR_LUT_PER_MULTIPLIER,
    SFCSR_LUT_PER_REGROUPED_MULTIPLIER,
    SFCSR_LUT_PER_SMALL_MULTIPLIER,
''')])

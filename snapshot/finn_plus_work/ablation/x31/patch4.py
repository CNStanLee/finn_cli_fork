import sys
R = sys.argv[1] + "/tests/fpgadataflow/"
def edit(path, pairs):
    s = open(R + path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old)
        s = s.replace(old, new)
    open(R + path, "w").write(s)
edit("test_da_codegen.py", [('''        "fused",
        clk_ns=5.0,
        act_mode="compare",
''', '''        "fused",
        latency_cutoff=1000.0,  # one stage: a comparison and the use of its sign stay together
        act_mode="compare",
''')])
edit("test_fuse_unrolled_layers.py", [
    ('''    """At this throughput every layer stays folded if it is compared on its own, but the
    first two are cheaper as one fused graph."""
''', '''    """At this throughput the later layers stay folded if they are compared on their own, but
    are cheaper as a part of the fused graph, which also saves the streams between them."""
'''),
    ("            target_fps=10_000_000,\n", "            target_fps=12_000_000,\n"),
    ('''        total = json.loads((output / "report" / "estimate_layer_resources.json").read_text())
        return ModelWrapper(str(model)), lut_equivalents(total["total"])
''', '''        total = json.loads((output / "report" / "estimate_layer_resources.json").read_text())
        wrapper = ModelWrapper(str(model))
        streams = sum(
            inst.get_instream_width(0) + inst.get_outstream_width(0)
            for inst in map(getCustomOp, wrapper.graph.node)
        )
        return wrapper, lut_equivalents(total["total"]) + streams
'''),
    ('''    assert op_types(single) == ["MVAU_rtl", "Thresholding_rtl"] * 2 + ["MVAU_rtl"]
    assert op_types(fused) == ["FusedLayers_rtl", "MVAU_rtl"]
    assert fused_cost < single_cost
''', '''    assert op_types(single) == ["FusedLayers_rtl", "MVAU_rtl", "Thresholding_rtl", "MVAU_rtl"]
    assert op_types(fused) == ["FusedLayers_rtl"]
    assert fused_cost < single_cost
''')])

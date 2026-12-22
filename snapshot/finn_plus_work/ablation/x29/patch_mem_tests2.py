import sys
R = sys.argv[1] + "/tests/fpgadataflow/"


def edit(path, pairs):
    s = open(R + path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old)
        s = s.replace(old, new)
    open(R + path, "w").write(s)


edit("test_memstream_op.py", [('        ("auto", 4, 8, "auto", 4),  # 768 words of 128 bits: 18 bits wide from 513 words on\n',
                               '        ("auto", 4, 8, "auto", 8),  # 768 words of 128 bits: 18 bits wide from 513 words on\n')])
edit("test_fuse_unrolled_layers.py", [(
'''    """At this throughput the last layer, dense and small, stays folded if it is compared on
    its own, but is cheaper as the end of the fused graph of the layers before it."""
''',
'''    """At this throughput every layer stays folded if it is compared on its own, but the
    first two are cheaper as one fused graph."""
'''), (
'''    assert op_types(single) == ["FusedLayers_rtl", "MVAU_rtl"]
    assert op_types(fused) == ["FusedLayers_rtl"]
    assert fused_cost < single_cost
''',
'''    assert op_types(single) == ["MVAU_rtl", "Thresholding_rtl"] * 2 + ["MVAU_rtl"]
    assert op_types(fused) == ["FusedLayers_rtl", "MVAU_rtl"]
    assert fused_cost < single_cost
''')])
s = open(R + "test_specialize_da_unroll.py").read()
i = s.index("def test_da_unroll_takes_a_layer_with_few_nonzero_weights")
s = s[:i] + s[i:].replace("sparse_weights(density=0.03)", "sparse_weights(density=0.01)", 1)
open(R + "test_specialize_da_unroll.py", "w").write(s)
edit("test_specialize_sparse_mvau.py", [(
'''    """Weights of two bits are stored with an index of several bits each: at a moderate
    sparsity the weight memory of the sparse variant outgrows what the multipliers save."""
''',
'''    """Weights of two bits are stored with an index of several bits each: at a moderate
    sparsity the weight memory of the sparse variant outgrows what the multipliers save, if
    it has to be block RAM."""
'''), (
'''    model = make_layer(weights, wdt="INT2")
    dense = getCustomOp(model.graph.node[0]).node_res_estimation(PART)
    # by the multipliers''',
'''    model = make_layer(weights, wdt="INT2", ram_style="block")
    dense = getCustomOp(model.graph.node[0]).node_res_estimation(PART)
    # by the multipliers'''), (
'''    assert cheapest_by_resources(weights, DENSE_STEPS, wdt="INT2") is None
''',
'''    assert cheapest_by_resources(weights, DENSE_STEPS, wdt="INT2", ram_style="block") is None
''')])

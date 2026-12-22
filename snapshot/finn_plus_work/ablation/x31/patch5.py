import sys
R = sys.argv[1] + "/tests/fpgadataflow/"
def edit(path, pairs):
    s = open(R + path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old)
        s = s.replace(old, new)
    open(R + path, "w").write(s)
edit("test_da_codegen.py", [('''            uses = set(re.findall(rf"\\b{name}(\\[[\\d:]+\\])", module)) - {f"[{top}:0]"}
''', '''            # the value itself or its negation
            negated = re.search(rf"fused_negative #\\([^)]*\\) op_\\d+ \\({name}, (v\\d+)", module)
            name = negated.group(1) if negated else name
            uses = set(re.findall(rf"\\b{name}(\\[[\\d:]+\\])", module)) - {f"[{top}:0]"}
''')])
edit("test_fuse_unrolled_layers.py", [
    ('''    """At this throughput the later layers stay folded if they are compared on their own, but
    are cheaper as a part of the fused graph, which also saves the streams between them."""
''', '''    """At this throughput the last layer, dense and small, stays folded if it is compared on
    its own, but is cheaper as the end of the fused graph of the layers before it, which also
    saves the stream between them."""
'''),
    ("            target_fps=12_000_000,\n", "            target_fps=15_000_000,\n"),
    ('''    assert op_types(single) == ["FusedLayers_rtl", "MVAU_rtl", "Thresholding_rtl", "MVAU_rtl"]
''', '''    assert op_types(single) == ["FusedLayers_rtl", "MVAU_rtl"]
''')])

import sys
R = sys.argv[1] + "/"
F = "src/finn/custom_op/fpgadataflow/rtl/"


def edit(path, pairs):
    s = open(R + path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old)
        s = s.replace(old, new)
    open(R + path, "w").write(s)


M = "_RAMB18_ASPECT_RATIOS = ((512, 36), (1024, 18), (2048, 9), (4096, 4), (8192, 2), (16384, 1))\n"
s = open(R + F + "matrixvectoractivation_rtl.py").read()
i = s.index(M)
j = s.rfind("\n\n", 0, i) + 2  # the comment above it
comment = s[j:i]
print("comment moved:", comment)
s = s[:j] + s[i + len(M):].lstrip("\n")
s = s.replace("in _RAMB18_ASPECT_RATIOS if", "in RAMB18_ASPECT_RATIOS if")
assert "_RAMB18_ASPECT_RATIOS" not in s.replace("RAMB18_ASPECT_RATIOS", "X") and s.count("RAMB18_ASPECT_RATIOS") == 1
k = s.index("from finn.util.")
s = s[:k] + "from finn.util.memutil import RAMB18_ASPECT_RATIOS\n" + s[k:]
open(R + F + "matrixvectoractivation_rtl.py", "w").write(s)
s = open(R + "src/finn/util/memutil.py").read()
k = s.index("mem_primitives_versal")
k = s.rfind("\n\n", 0, k) + 2
s = s[:k] + comment + M[1:] + "\n" + s[k:]
open(R + "src/finn/util/memutil.py", "w").write(s)

edit(F + "thresholding_rtl.py", [(
"from finn.util.memutil import get_memutil_alternatives, mem_primitives_versal\n",
"from finn.util.memutil import (\n    RAMB18_ASPECT_RATIOS,\n    get_memutil_alternatives,\n    mem_primitives_versal,\n)\n"), (
"from finn.util.exception import FINNInternalError, FINNUserError\n",
"from finn.util.basic import is_versal\nfrom finn.util.exception import FINNInternalError, FINNUserError\n"), (
'''class Thresholding_rtl(Thresholding, RTLBackend):
''',
'''# Synthesis puts a read-only threshold memory of at least this size into block RAM (Vivado
# 2022.2, UltraScale+): 64 x 16 and 128 x 8 bits are, 64 x 15 bits are not
THRESHOLD_BRAM_MIN_BITS = 1024


class Thresholding_rtl(Thresholding, RTLBackend):
''')])

p = R + "tests/fpgadataflow/test_memstream_op.py"
s = open(p).read()
s += '''

@pytest.mark.parametrize(
    "units,placed",
    [
        # (channels, PE, threshold bits) of the 4 bit activations of three JSC classifiers
        ([(64, 1, 16), (32, 1, 12), (32, 1, 11)], 8),
        ([(64, 4, 15), (32, 2, 13), (32, 2, 12)], 8),
        ([(64, 1, 10), (32, 1, 9), (32, 1, 8)], 7),
    ],
)
@pytest.mark.fpgadataflow
def test_threshold_memories_of_placed_designs(units: list, placed: int) -> None:
    """The estimate has the RAMB18s that the threshold units of placed designs take."""
    part = "xczu7ev-ffvc1156-2-e"
    total = 0
    for channels, pe, bits in units:
        node = helper.make_node(
            "Thresholding_rtl",
            ["inp", "thresholds"],
            ["outp"],
            domain="finn.custom_op.fpgadataflow.rtl",
            backend="fpgadataflow",
            NumChannels=channels,
            PE=pe,
            numSteps=15,
            inputDataType=f"INT{bits}",
            weightDataType=f"INT{bits}",
            outputDataType="UINT4",
            numInputVectors=[1],
        )
        inst = getCustomOp(node)
        total += inst.bram_estimation(part)
        assert inst.uram_estimation(part) == 0
        assert inst.lut_estimation(part) >= pe * 4 * bits
        assert 0 < inst.bram_efficiency_estimation(part) <= 1
        # with a depth trigger the request decides
        inst.set_nodeattr("depth_trigger_bram", 1 << 20)
        inst.set_nodeattr("depth_trigger_uram", 1 << 21)
        assert inst.bram_estimation(part) == 0
    assert total == placed
'''
open(p, "w").write(s)
p = R + "CHANGELOG.md"
s = open(p).read()
i = s.index("### Changed\n") + len("### Changed\n")
s = s[:i] + ("- **Threshold memories in the estimates**: `Thresholding_rtl` without depth triggers is estimated with the memories that synthesis chooses on UltraScale+ (block RAM from 1024 bits on) and its "
     "comparators, so that the choice between folded and fused layers counts the block RAM of standalone thresholds\n") + s[i:]
open(p, "w").write(s)

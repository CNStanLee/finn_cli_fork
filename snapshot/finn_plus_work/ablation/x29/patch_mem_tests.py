import sys
R = sys.argv[1] + "/"
p = R + "tests/fpgadataflow/test_memstream_op.py"
s = open(p).read()
old = "from finn.custom_op.fpgadataflow.memstream import MemStreamOp, memstream_cascade_height\n"
assert s.count(old) == 1
s = s.replace(old, """from finn.custom_op.fpgadataflow.memstream import (
    MemStreamOp,
    memstream_cascade_height,
    memstream_in_lutram,
)
""")
s += '''

@pytest.mark.parametrize(
    "depth,width,lutram",
    [
        # out-of-context synthesis of memstream with RAM_STYLE "auto" (U55C, Vivado 2022.2)
        (12, 3073, True),
        (27, 3073, True),
        (28, 1921, True),
        (28, 3073, False),
        (30, 1921, False),
        (32, 961, True),
        (32, 1921, False),
        (48, 513, True),
        (48, 961, False),
        (55, 257, True),
        (55, 513, False),
        (64, 129, True),
        (64, 257, False),
        (96, 129, True),
        (96, 257, False),
        (128, 33, True),
        (128, 65, False),
        (256, 9, True),
        (256, 16, False),
        (477, 257, False),
        # weight memories of placed designs
        (16, 864, True),
        (24, 3073, True),
        (64, 161, True),
        (30, 2560, False),
        (55, 961, False),
        (120, 321, False),
        (128, 64, False),
        (477, 9, False),
        (96, 41, True),
    ],
)
def test_memstream_in_lutram(depth: int, width: int, lutram: bool) -> None:
    """The rule for "auto" has the memories that synthesis infers."""
    assert memstream_in_lutram("xcu55c-fsvh2892-2L-e", "auto", depth, width) == lutram
    assert memstream_in_lutram("xcu55c-fsvh2892-2L-e", "distributed", depth, width)
    assert not memstream_in_lutram("xcu55c-fsvh2892-2L-e", "block", depth, width)
    assert not memstream_in_lutram("xcu55c-fsvh2892-2L-e", "ultra", depth, width)
    # fitted to UltraScale+ only
    assert not memstream_in_lutram("xcv80-lsva4737-2MHP-e-S", "auto", depth, width)
    assert not memstream_in_lutram("xc7z020clg400-1", "auto", depth, width)


@pytest.mark.parametrize("impl_style", ["hls", "rtl"])
@pytest.mark.parametrize(
    "ram_style,pe,simd,style,brams",
    [
        ("auto", 32, 32, "distributed", 0),  # 24 words of 4096 bits
        ("block", 32, 32, "block", 114),
        ("auto", 4, 8, "auto", 4),  # 768 words of 128 bits: 18 bits wide from 513 words on
    ],
)
@pytest.mark.fpgadataflow
def test_fpgadataflow_mvau_shallow_weight_memory(
    tmp_path: Path, impl_style: str, ram_style: str, pe: int, simd: int, style: str, brams: int
) -> None:
    """The estimates put a shallow weight memory into LUTs instead of block RAM, and the
    generated wrapper asks synthesis for the same."""
    part = "xczu7ev-ffvc1156-2-e"
    weights = gen_finn_dt_tensor(DataType["INT4"], (192, 128))
    model = make_single_fclayer_modelwrapper(
        weights, pe, simd, DataType["INT4"], DataType["INT4"], DataType["INT32"]
    )
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("mem_mode", "internal_decoupled")
    inst.set_nodeattr("ram_style", ram_style)
    inst.set_nodeattr("preferred_impl_style", impl_style)
    model = model.transform(SpecializeLayers(part))
    node = model.graph.node[0]
    inst = getCustomOp(node)
    assert node.op_type == f"MVAU_{impl_style}"
    assert inst.bram_estimation(part) == brams
    luts = inst.lut_estimation(part)
    inst.set_nodeattr("ram_style", "block")
    weight_luts = 4 * pe * simd * -(-192 * 128 // (pe * simd) // 64)
    assert luts - inst.lut_estimation(part) == (weight_luts if style == "distributed" else 0)
    inst.set_nodeattr("ram_style", ram_style)
    inst.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    inst.generate_hdl_memstream(part)
    wrapper = (tmp_path / f"{node.name}_memstream_wrapper.v").read_text()
    assert f'RAM_STYLE = "{style}",' in wrapper
'''
open(p, "w").write(s)

p = R + "CHANGELOG.md"
s = open(p).read()
i = s.index("### Changed\n") + len("### Changed\n")
s = s[:i] + ("- **Shallow weight memories in distributed RAM**: with `ram_style: auto` on UltraScale+ the resource estimates of `MVAU_hls` and `MVAU_rtl` (dense and sparse) now follow the memory that "
     "synthesis infers (`memstream_in_lutram`, fitted to out-of-context runs) instead of counting block RAM at any depth, so that `target_fps` foldings, the sparse MVU and the distributed-arithmetic "
     "MVU are compared at their real cost. The generated memstream asks for distributed RAM in the same cases, and `memstream.sv` rounds the depth of a distributed RAM up to a power of two "
     "(up to 128 words): 24 words of 961 bits took 3384 LUTs, 32 words take 1939\n") + s[i:]
open(p, "w").write(s)

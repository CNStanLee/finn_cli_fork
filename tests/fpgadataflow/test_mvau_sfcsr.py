"""Tests for the sparse RTL MVAU on SF-CSR weights (``MVAU_rtl`` with ``weight_format=sfcsr``)
that run without Vivado: constraints, sizes, estimates and the generated files.

The RTL simulation of the core against the ONNX reference is part of
``test_fpgadataflow_mvau.py``.
"""

import pytest

import numpy as np
from onnx import TensorProto, helper
from pathlib import Path
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.basic import qonnx_make_model

from finn.analysis.fpgadataflow.empirical_qor_estimation import uncovered_variant
from finn.custom_op.fpgadataflow.rtl.matrixvectoractivation_rtl import (
    SFCSR_LUT_BASE,
    SFCSR_LUT_PER_MULTIPLIER,
    SFCSR_LUT_PER_REGROUPED_MULTIPLIER,
    SFCSR_LUT_PER_REORDER_BIT,
    SFCSR_LUT_PER_SMALL_MULTIPLIER,
    MVAU_rtl,
)
from finn.util.exception import FINNFoldingError, FINNInternalError, FINNUserError
from finn.util.sfcsr import (
    SFCSRWeights,
    cheapest_sfcsr_window,
    decode_sfcsr,
    lane_block_order,
    out_word_width,
    sfcsr_group_beats,
    sfcsr_row_groups,
    sfcsr_window_beats,
    sfcsr_windows,
    sfcsr_word_width,
    sfidx_width,
)

PART = "xczu7ev-ffvc1156-2-e"
MW, MH = 32, 16
PE, SIMD = 4, 8


def sparse_weights(seed: int, density: float = 0.15) -> np.ndarray:
    """Return random INT4 weights of shape (MW, MH), as an MVAU stores them."""
    rng = np.random.default_rng(seed)
    values = rng.integers(1, 8, size=(MW, MH)) * rng.choice([-1, 1], size=(MW, MH))
    return (values * (rng.random((MW, MH)) < density)).astype(np.float32)


def make_mvau(
    weights: np.ndarray | None, variant: str = "rtl", **attrs: int | str | list[int]
) -> tuple[ModelWrapper, MVAU_rtl]:
    """Return a model with a single MVAU and the instance of that node.

    The node is an ``MVAU_rtl`` in SF-CSR mode with PE=4 and SIMD=8 unless the attributes
    say otherwise, and has no weight initializer if ``weights`` is None.
    """
    node_attrs = {
        "MW": MW,
        "MH": MH,
        "SIMD": SIMD,
        "PE": PE,
        "inputDataType": "UINT4",
        "weightDataType": "INT4",
        "outputDataType": "INT16",
        "ActVal": 0,
        "binaryXnorMode": 0,
        "noActivation": 1,
        "numInputVectors": [1],
        "mem_mode": "internal_decoupled",
        "resType": "lut",
    }
    if variant == "rtl":
        node_attrs["weight_format"] = "sfcsr"
    node_attrs.update(attrs)
    node = helper.make_node(
        "MVAU_" + variant,
        ["inp", "weights"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow." + variant,
        backend="fpgadataflow",
        name="mvau",
        **node_attrs,
    )
    graph = helper.make_graph(
        [node],
        "graph",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, MW])],
        [helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, MH])],
    )
    model = ModelWrapper(qonnx_make_model(graph))
    if weights is not None:
        model.set_initializer("weights", weights)
    model.set_tensor_datatype("weights", DataType[str(node_attrs["weightDataType"])])
    return model, getCustomOp(model.graph.node[0])


def read_weight_memory(path: Path, pe: int, simd: int, weight_bits: int) -> SFCSRWeights:
    """Read a weight memory image back into SF-CSR form with plain bit operations."""
    index_bits = sfidx_width(MW // simd)
    slots = pe * simd
    words = [int(line, 16) for line in path.read_text().split()]
    val = np.zeros((len(words), pe, simd), dtype=np.int64)
    sfidx = np.zeros((len(words), pe, simd), dtype=np.int64)
    last = np.zeros(len(words), dtype=bool)
    for beat, word in enumerate(words):
        for slot in range(slots):
            raw = (word >> (slot * weight_bits)) & ((1 << weight_bits) - 1)
            val[beat, slot // simd, slot % simd] = (
                raw - (1 << weight_bits) if raw >> (weight_bits - 1) else raw
            )
            sfidx[beat, slot // simd, slot % simd] = (
                word >> (slots * weight_bits + slot * index_bits)
            ) & ((1 << index_bits) - 1)
        last[beat] = (word >> (slots * (weight_bits + index_bits))) & 1
    return SFCSRWeights(sfidx=sfidx, val=val, last=last, num_input_words=MW // simd)


@pytest.mark.fpgadataflow
def test_weight_format_defaults_to_dense() -> None:
    """Without the attribute an MVAU_rtl keeps the dense weight stream and schedule."""
    _, inst = make_mvau(sparse_weights(0), weight_format="dense")
    assert not inst._is_sfcsr_mode()
    assert inst.get_instream_width(1) == PE * SIMD * 4
    assert inst.memstream_depth() == (MH // PE) * (MW // SIMD)
    assert inst.get_exp_cycles() == (MH // PE) * (MW // SIMD)
    assert inst._rtllib_dir().name == "mvu"
    _, default = make_mvau(sparse_weights(0))
    assert default.get_nodeattr_types()["weight_format"][2] == "dense"


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("variant", ["hls", "rtl"])
@pytest.mark.parametrize(
    "attrs, bram, uram",
    [
        # 16 words of 128 bits
        ({"ram_style": "block"}, 4, 0),
        ({"ram_style": "distributed"}, 0, 0),
        ({"ram_style": "ultra"}, 0, 2),
        # 512 words of 8 bits
        ({"ram_style": "block", "PE": 1, "SIMD": 1}, 1, 0),
        # 32768 words of 128 bits for a 1024 x 1024 matrix
        ({"ram_style": "block", "MW": 1024, "MH": 1024}, 256, 0),
        ({"ram_style": "ultra", "MW": 1024, "MH": 1024}, 0, 16),
    ],
)
def test_memory_estimates_of_dense_mvau_are_unchanged(
    variant: str, attrs: dict, bram: int, uram: int
) -> None:
    """The block and ultra RAM estimates of the dense MVAUs match the values derived by hand
    from the estimation model, which the sparse core shares with a different memory shape."""
    attrs = {"weightDataType": "INT4", **attrs}
    if variant == "rtl":
        attrs["weight_format"] = "dense"
    else:
        attrs["PE"] = 4 if attrs.get("PE", PE) == PE else attrs["PE"]
    _, inst = make_mvau(None, variant=variant, **attrs)
    pe, simd = inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")
    mw, mh = inst.get_nodeattr("MW"), inst.get_nodeattr("MH")
    assert inst._weight_memory_shape() == (mw * mh / (pe * simd), pe * simd * 4)
    assert inst.bram_estimation(PART) == bram
    assert inst.uram_estimation(PART) == uram


@pytest.mark.fpgadataflow
def test_sfcsr_sizes_before_and_after_counting_the_beats(finn_test_seed: int) -> None:
    """The weight stream carries SF-CSR beats; cycles and memory depth follow their number."""
    weights = sparse_weights(finn_test_seed)
    model, inst = make_mvau(weights, numInputVectors=[1, 3, 3])
    input_words, dense_steps = MW // SIMD, (MH // PE) * (MW // SIMD)
    word_width = sfcsr_word_width(PE, SIMD, input_words, 4)
    assert inst._is_sfcsr_mode()
    assert inst._rtllib_dir().name == "mvu_sfcsr"
    assert inst.get_instream_width(1) == word_width == PE * SIMD * (4 + 2) + 1
    assert inst.get_instream_width_padded(1) == 200
    assert inst.get_instream_width(0) == SIMD * 4
    # the dense schedule is the upper bound as long as the beats are unknown
    assert inst.get_nodeattr("sfcsr_beats") == 0
    assert inst.memstream_depth() == dense_steps
    assert inst.get_exp_cycles() == dense_steps * 9

    inst.prepare_sfcsr(model)
    beats = int(sfcsr_group_beats(weights.T, PE, SIMD).sum())
    assert 0 < beats < dense_steps
    assert inst.get_nodeattr("sfcsr_beats") == beats
    assert inst.memstream_depth() == beats
    assert inst._weight_memory_shape() == (beats, word_width)
    assert inst.get_exp_cycles() == max(input_words, beats) * 9


@pytest.mark.fpgadataflow
def test_sfcsr_cycles_are_bounded_by_the_input_words() -> None:
    """A layer cannot be faster than its input vector arrives."""
    weights = np.zeros((MW, MH), dtype=np.float32)
    weights[0, 0] = 3
    model, inst = make_mvau(weights)
    inst.prepare_sfcsr(model)
    assert inst.get_nodeattr("sfcsr_beats") == MH // PE  # one beat per row group
    assert inst.get_exp_cycles() == MW // SIMD


@pytest.mark.fpgadataflow
def test_sfcsr_beats_follow_the_folding(finn_test_seed: int) -> None:
    """Counting the beats again after a new folding updates sizes and cycles."""
    weights = sparse_weights(finn_test_seed)
    model, inst = make_mvau(weights)
    inst.prepare_sfcsr(model)
    folded = inst.get_nodeattr("sfcsr_beats")
    assert inst.get_nodeattr("sfcsr_folding") == [PE, SIMD]
    inst.set_nodeattr("PE", 1)
    inst.set_nodeattr("SIMD", 1)
    # the count of another folding is not used: back to the dense schedule
    assert inst.memstream_depth() == MW * MH
    assert inst.get_exp_cycles() == MW * MH
    inst.prepare_sfcsr(model)
    assert inst.get_nodeattr("sfcsr_folding") == [1, 1]
    serial = inst.get_nodeattr("sfcsr_beats")
    assert serial == int(sfcsr_group_beats(weights.T, 1, 1).sum())
    assert serial > folded
    assert inst.get_instream_width(1) == 4 + 5 + 1
    assert inst.get_exp_cycles() == max(MW, serial)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "attrs, message",
    [
        ({"mem_mode": "internal_embedded"}, "set mem_mode to internal_decoupled"),
        ({"mem_mode": "external"}, "set mem_mode to internal_decoupled"),
        ({"noActivation": 0}, "requires standalone thresholds"),
        ({"binaryXnorMode": 1}, "does not support binaryXnorMode"),
        ({"inputDataType": "FIXED<8,4>"}, "needs integer or BIPOLAR activations"),
        ({"weightDataType": "BIPOLAR"}, "needs integer weights other than BIPOLAR"),
        ({"runtime_writeable_weights": 1}, "runtime_writeable_weights is not possible"),
        ({"mlo_max_iter": 2}, "cannot be used inside a loop body"),
        ({"TH": 2}, "does not support tiling"),
        ({"pumpedCompute": 1}, "does not support clock pumping"),
        ({"pumpedMemory": 1}, "does not support clock pumping"),
    ],
)
def test_sfcsr_constraints(attrs: dict, message: str) -> None:
    """Every requirement of the sparse core is reported with a FINNUserError."""
    model, inst = make_mvau(sparse_weights(0), **attrs)
    with pytest.raises(FINNUserError, match=message):
        inst.prepare_sfcsr(model)
    assert inst.get_nodeattr("sfcsr_beats") == 0


@pytest.mark.fpgadataflow
def test_sfcsr_requires_static_weights() -> None:
    """Weights that are not an initializer cannot be converted."""
    model, inst = make_mvau(None)
    with pytest.raises(FINNUserError, match="requires static weights"):
        inst.prepare_sfcsr(model)
    # without a model only the attributes are checked
    inst._check_sfcsr_constraints()


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("attrs", [{"PE": 3}, {"SIMD": 5}])
def test_sfcsr_rejects_illegal_folding(attrs: dict) -> None:
    """An illegal folding is a folding error, as for the dense MVAU."""
    model, inst = make_mvau(sparse_weights(0), **attrs)
    with pytest.raises(FINNFoldingError):
        inst.prepare_sfcsr(model)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("pe, simd", [(4, 8), (1, 1), (16, 32), (2, 16), (16, 1)])
def test_sfcsr_weight_memory_image(pe: int, simd: int, finn_test_seed: int, tmp_path: Path) -> None:
    """The weight memory image holds one beat per line and decodes back to the weights."""
    weights = sparse_weights(finn_test_seed)
    model, inst = make_mvau(weights, PE=pe, SIMD=simd)
    inst.generate_params(model, tmp_path)
    lines = (tmp_path / "memblock.dat").read_text().split()
    beats = inst.get_nodeattr("sfcsr_beats")
    assert beats == int(sfcsr_group_beats(weights.T, pe, simd).sum())
    assert len(lines) == beats == inst.memstream_depth()
    digits = -(-inst.get_instream_width(1) // 4)
    assert all(len(line) == digits for line in lines)
    stored = read_weight_memory(tmp_path / "memblock.dat", pe, simd, weight_bits=4)
    assert stored.groups == MH // pe
    assert np.array_equal(decode_sfcsr(stored), weights.T)


@pytest.mark.fpgadataflow
def test_sfcsr_generate_params_leaves_dense_files_to_the_dense_mvau(tmp_path: Path) -> None:
    """Only the weight memory image is written in SF-CSR mode."""
    model, inst = make_mvau(sparse_weights(0))
    inst.generate_params(model, tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["memblock.dat"]


@pytest.mark.fpgadataflow
def test_sfcsr_generated_hdl(finn_test_seed: int, tmp_path: Path) -> None:
    """The wrapper, the weight memory image and the memstream are generated for the node."""
    weights = sparse_weights(finn_test_seed)
    model, inst = make_mvau(weights, inputDataType="INT4")
    inst.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    inst.generate_hdl(model, PART, 5.0)
    beats = inst.get_nodeattr("sfcsr_beats")
    assert beats == int(sfcsr_group_beats(weights.T, PE, SIMD).sum())

    assert inst.get_nodeattr("gen_top_module") == "mvau"
    assert inst.get_nodeattr("ipgen_path") == inst.get_nodeattr("ip_path") == str(tmp_path)
    wrapper = (tmp_path / "mvau_wrapper.v").read_text()
    assert "$" not in wrapper
    assert "module mvau #(" in wrapper
    assert "mvu_sfcsr_axi #(" in wrapper
    for line in (
        "parameter\tMW = 32,",
        "parameter\tMH = 16,",
        "parameter\tPE = 4,",
        "parameter\tSIMD = 8,",
        "parameter\tACTIVATION_WIDTH = 4,",
        "parameter\tWEIGHT_WIDTH = 4,",
        "parameter\tACCU_WIDTH = 16,",
        "parameter\tSIGNED_ACTIVATIONS = 1,",
        "parameter\tSIGNED_WEIGHTS = 1,",
        "parameter\tSIGNED_OUTPUT = 1,",
        "parameter\tMULT_STYLE = 1,",
        "parameter\tSFIDX_WIDTH = 2,",
    ):
        assert line in wrapper, line

    memstream = (tmp_path / "mvau_memstream_wrapper.v").read_text()
    assert "module mvau_memstream_wrapper #(" in memstream
    assert f"parameter  DEPTH = {beats}," in memstream
    assert "parameter  WIDTH = 200," in memstream
    assert str(tmp_path / "memblock.dat") in memstream
    assert len((tmp_path / "memblock.dat").read_text().split()) == beats

    assert inst.get_rtl_file_list(abspath=False) == ["mvau_wrapper.v", "mvu_sfcsr_axi.sv"]
    absolute = inst.get_rtl_file_list(abspath=True)
    assert absolute[0] == str(tmp_path / "mvau_wrapper.v")
    assert absolute[1].endswith("finn-rtllib/mvu_sfcsr/mvu_sfcsr_axi.sv")
    assert all(Path(path).is_file() for path in absolute)
    assert any(path.endswith("finn-rtllib/mvu_sfcsr") for path in inst.get_verilog_paths())


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "attrs, mult_style, sfidx_bits, signed_act, signed_out",
    [
        ({"resType": "auto"}, 0, 2, 0, 1),
        ({"resType": "dsp"}, 2, 2, 0, 1),
        ({"SIMD": 32, "outputDataType": "UINT16"}, 1, 1, 0, 0),
        ({"SIMD": 1, "inputDataType": "INT8"}, 1, 5, 1, 1),
    ],
)
def test_sfcsr_wrapper_parameters(
    attrs: dict, mult_style: int, sfidx_bits: int, signed_act: int, signed_out: int, tmp_path: Path
) -> None:
    """The wrapper parameters follow the attributes and datatypes of the node."""
    model, inst = make_mvau(sparse_weights(0), **attrs)
    inst.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    inst.generate_hdl(model, PART, 5.0)
    wrapper = (tmp_path / "mvau_wrapper.v").read_text()
    assert f"parameter\tMULT_STYLE = {mult_style}," in wrapper
    assert f"parameter\tSFIDX_WIDTH = {sfidx_bits}," in wrapper
    assert f"parameter\tSIGNED_ACTIVATIONS = {signed_act}," in wrapper
    assert f"parameter\tSIGNED_OUTPUT = {signed_out}," in wrapper


@pytest.mark.fpgadataflow
def test_sfcsr_bipolar_activations(tmp_path: Path) -> None:
    """Bipolar activations are supported, as single bits that stand for -1 and +1."""
    model, inst = make_mvau(sparse_weights(0), inputDataType="BIPOLAR")
    inst.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    inst.generate_hdl(model, PART, 5.0)
    wrapper = (tmp_path / "mvau_wrapper.v").read_text()
    assert "$" not in wrapper
    assert "parameter\tBIPOLAR_ACTIVATIONS = 1," in wrapper
    assert "parameter\tSIGNED_ACTIVATIONS = 0," in wrapper
    assert "parameter\tACTIVATION_WIDTH = 1," in wrapper
    assert inst.get_instream_width(0) == SIMD
    # other activations are not bipolar
    model, inst = make_mvau(sparse_weights(0), inputDataType="INT4")
    inst.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    inst.generate_hdl(model, PART, 5.0)
    assert "parameter\tBIPOLAR_ACTIVATIONS = 0," in (tmp_path / "mvau_wrapper.v").read_text()


@pytest.mark.fpgadataflow
def test_sfcsr_generate_hdl_checks_the_constraints(tmp_path: Path) -> None:
    """No files are generated for a node that the sparse core cannot implement."""
    model, inst = make_mvau(sparse_weights(0), noActivation=0)
    inst.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    with pytest.raises(FINNUserError, match="requires standalone thresholds"):
        inst.generate_hdl(model, PART, 5.0)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(FINNInternalError, match="the sparse core is generated by generate_hdl"):
        inst.prepare_codegen_default(PART, 5.0)


@pytest.mark.fpgadataflow
def test_sfcsr_ip_integration_commands(tmp_path: Path) -> None:
    """The core sits next to its memstream in the hierarchy of the node, without a 2x clock."""
    model, inst = make_mvau(sparse_weights(0))
    inst.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    inst.generate_hdl(model, PART, 5.0)
    commands = inst.code_generation_ipi()
    script = "\n".join(commands)
    assert "create_bd_cell -type hier mvau" in commands
    assert "create_bd_cell -type hier -reference mvau /mvau/mvau" in commands
    assert f"add_files -norecurse {tmp_path / 'mvau_wrapper.v'}" in commands
    assert any(cmd.endswith("finn-rtllib/mvu_sfcsr/mvu_sfcsr_axi.sv") for cmd in commands)
    assert "create_bd_cell -type hier -reference mvau_memstream_wrapper /mvau/mvau_wstrm" in script
    assert (
        "[get_bd_intf_pins mvau/mvau_wstrm/m_axis_0] [get_bd_intf_pins mvau/mvau/in1_V]" in script
    )
    # the 2x clock input of the memstream is tied to the clock, the core has none
    assert "[get_bd_pins mvau/mvau/ap_clk2x]" not in script
    assert "mvu_vvu_axi.sv" not in script


@pytest.mark.fpgadataflow
def test_sfcsr_resource_estimates(finn_test_seed: int) -> None:
    """The estimates follow the multiplier style and the shape of the weight memory."""
    weights = sparse_weights(finn_test_seed)
    model, lut = make_mvau(weights, resType="lut", ram_style="block")
    lut.prepare_sfcsr(model)
    beats, word_width = lut.get_nodeattr("sfcsr_beats"), lut.get_instream_width(1)
    assert lut.dsp_estimation(PART) == 0
    assert lut.lut_estimation(PART) > 0
    # 193 bit wide words in up to 512 deep block RAMs of 36 bits
    assert lut.bram_estimation(PART) == -(-word_width // 36)
    assert lut.uram_estimation(PART) == 0

    model, dsp = make_mvau(weights, resType="dsp", ram_style="block")
    dsp.prepare_sfcsr(model)
    assert dsp.dsp_estimation(PART) == PE * SIMD
    # with DSPs only the adder tree is left of the 4 x 4 bit multipliers, which take a LUT
    # per partial product bit, their adder and the share fitted to synthesis results
    adder_tree = PE * (SIMD - 1) * 10
    assert lut.lut_estimation(PART) - dsp.lut_estimation(PART) == (
        PE * SIMD * (4 * 4 + 8 + SFCSR_LUT_PER_MULTIPLIER) + PE * 10 - adder_tree
    )
    assert dsp.lut_estimation(PART) > SFCSR_LUT_BASE

    model, distributed = make_mvau(weights, resType="lut", ram_style="distributed")
    distributed.prepare_sfcsr(model)
    assert distributed.bram_estimation(PART) == 0
    assert distributed.lut_estimation(PART) - lut.lut_estimation(PART) == word_width * -(
        -beats // 64
    )
    resources = lut.node_res_estimation(PART)
    assert resources["LUT"] == lut.lut_estimation(PART)
    assert resources["DSP"] == 0


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    ("mw", "idt", "luts_per_bit", "brams_per_slot"),
    [
        (16, "UINT2", 1, 0),  # 32 entries: a LUT per slot and bit
        (128, "UINT2", 8, 0),  # 256 entries: two LUTs per 64 entries
        (2048, "UINT2", 128, 0),  # 4096 entries of 2 bits: not yet half a RAMB18
        (2048, "UINT4", 0, 1),  # 4096 entries of 4 bits: a RAMB18 per slot
        (4096, "UINT8", 0, 4),  # 8192 entries of 8 bits: four RAMB18s of 8192 x 2 per slot
    ],
)
def test_sfcsr_activation_memory_estimates(
    mw: int, idt: str, luts_per_bit: int, brams_per_slot: int
) -> None:
    """The activation memory of a slot holds both banks of the input words. It is estimated
    as distributed RAM up to half a RAMB18 and as block RAM beyond."""
    mh, pe, simd = 4, 2, 1

    def datapath_luts(matrix_width: int) -> tuple[MVAU_rtl, int]:
        """Return a node and its LUT estimate without the weight memory."""
        weights = np.zeros((matrix_width, mh), dtype=np.float32)
        weights[0, :] = 1
        model, inst = make_mvau(
            weights,
            MW=matrix_width,
            MH=mh,
            PE=pe,
            SIMD=simd,
            inputDataType=idt,
            ram_style="distributed",
        )
        inst.prepare_sfcsr(model)
        weight_luts = inst.get_instream_width(1) * -(-inst.get_nodeattr("sfcsr_beats") // 64)
        return inst, inst.lut_estimation(PART) - weight_luts

    inst, luts = datapath_luts(mw)
    # the weight memory is in distributed RAM
    assert inst.bram_estimation(PART) == pe * simd * brams_per_slot
    # against the same datapath with 32 entries, which take one LUT per slot and bit
    _, reference_luts = datapath_luts(16)
    assert luts - reference_luts == pe * simd * DataType[idt].bitwidth() * (luts_per_bit - 1)


def uneven_weights(seed: int) -> np.ndarray:
    """Return random INT4 weights of shape (MW, MH) whose outputs differ a lot in their
    numbers of nonzero weights."""
    rng = np.random.default_rng(seed)
    keep = rng.random((MW, MH)) < np.where(np.arange(MH) % 3 == 0, 0.6, 0.05)
    return sparse_weights(seed, density=1.0) * keep


@pytest.mark.fpgadataflow
def test_sfcsr_regroup_counts_the_beats_of_regrouped_rows(finn_test_seed: int) -> None:
    """With sfcsr_regroup the node counts the beats of the regrouped rows, and the count is
    tied to the attribute like it is to the folding."""
    weights = uneven_weights(finn_test_seed)
    plain_beats = int(sfcsr_group_beats(weights.T, PE, SIMD).sum())
    beats = int(sfcsr_group_beats(weights.T, PE, SIMD, regroup=True).sum())
    assert beats < plain_beats
    model, inst = make_mvau(weights)
    assert inst.get_nodeattr("sfcsr_regroup") == 0
    inst.prepare_sfcsr(model)
    assert inst.get_nodeattr("sfcsr_beats") == plain_beats
    assert inst.get_nodeattr("sfcsr_folding") == [PE, SIMD]

    inst.set_nodeattr("sfcsr_regroup", 1)
    # the count for the rows in their order does not apply any more
    assert inst.memstream_depth() == inst.calc_wmem()
    inst.prepare_sfcsr(model)
    assert inst.get_nodeattr("sfcsr_beats") == beats
    assert inst.get_nodeattr("sfcsr_folding") == [PE, SIMD, 1]
    assert inst.memstream_depth() == beats
    assert inst.get_exp_cycles() == max(MW // SIMD, beats)
    # the words of the weight memory are those of the format without regrouping
    assert inst.get_instream_width(1) == sfcsr_word_width(PE, SIMD, MW // SIMD, 4)

    inst.set_nodeattr("sfcsr_regroup", 0)
    assert inst.memstream_depth() == inst.calc_wmem()


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("regroup", [0, 1])
def test_sfcsr_regroup_generated_files(regroup: int, finn_test_seed: int, tmp_path: Path) -> None:
    """The weight memory holds the beats of the regrouped rows, and the wrapper passes the
    output word of every position of every row group to the core."""
    weights = uneven_weights(finn_test_seed)
    model, inst = make_mvau(weights, sfcsr_regroup=regroup)
    inst.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    inst.generate_hdl(model, PART, 5.0)
    groups, width = MH // PE, out_word_width(MH // PE)
    out_word = sfcsr_row_groups(weights.T, PE, SIMD)
    if not regroup:
        out_word = np.tile(np.arange(groups).reshape(groups, 1), (1, PE))

    wrapper = (tmp_path / "mvau_wrapper.v").read_text()
    assert "$" not in wrapper
    assert f".REGROUP({regroup})," in wrapper
    assert f".PERIOD({max(MW // SIMD, inst.get_nodeattr('sfcsr_beats'))})," in wrapper
    literal = wrapper.split(".OUT_WORD(")[1].split(")")[0]
    bits, value = literal.split("'h")
    assert int(bits) == groups * PE * width
    packed = int(value, 16)
    fields = [(packed >> (slot * width)) & ((1 << width) - 1) for slot in range(groups * PE)]
    assert np.array_equal(np.array(fields).reshape(groups, PE), out_word)

    stored = read_weight_memory(tmp_path / "memblock.dat", PE, SIMD, 4)
    assert stored.beats == inst.get_nodeattr("sfcsr_beats")
    assert stored.beats == sfcsr_group_beats(weights.T, PE, SIMD, regroup=bool(regroup)).sum()
    regrouped = SFCSRWeights(
        sfidx=stored.sfidx,
        val=stored.val,
        last=stored.last,
        num_input_words=stored.num_input_words,
        out_word=out_word,
    )
    assert np.array_equal(decode_sfcsr(regrouped), weights.T)


@pytest.mark.fpgadataflow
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
def test_sfcsr_regroup_resource_estimates(finn_test_seed: int) -> None:
    """Regrouped rows take a memory per position for the results instead of the output
    queue, in block RAM once it is large."""
    weights = uneven_weights(finn_test_seed)
    model, plain = make_mvau(weights, ram_style="distributed")
    plain.prepare_sfcsr(model)
    model, regrouped = make_mvau(weights, ram_style="distributed", sfcsr_regroup=1)
    regrouped.prepare_sfcsr(model)
    weight_luts = [
        inst.get_instream_width(1) * -(-inst.get_nodeattr("sfcsr_beats") // 64)
        for inst in (plain, regrouped)
    ]
    # 4 output words in a few banks of 16 bit results: distributed RAM instead of the queue,
    # and longer indices at every multiplier
    difference = (regrouped.lut_estimation(PART) - weight_luts[1]) - (
        plain.lut_estimation(PART) - weight_luts[0]
    )
    multipliers = PE * SIMD * SFCSR_LUT_PER_REGROUPED_MULTIPLIER
    assert multipliers < difference <= multipliers + PE * 16
    assert regrouped.bram_estimation(PART) == plain.bram_estimation(PART) == 0

    # 1024 output words of 16 bits fill more than half a RAMB18 per position
    tall = np.zeros((4, 4096), dtype=np.float32)
    tall[0, ::7] = 1
    model, inst = make_mvau(
        tall, MW=4, MH=4096, PE=4, SIMD=4, ram_style="distributed", sfcsr_regroup=1
    )
    inst.prepare_sfcsr(model)
    assert inst.bram_estimation(PART) == 4 * 4


@pytest.mark.fpgadataflow
def test_sfcsr_is_left_to_the_analytical_estimates() -> None:
    """The empirical QoR models were fitted on the dense RTL MVAU and do not apply."""
    model, inst = make_mvau(sparse_weights(0))
    reason = uncovered_variant(model.graph.node[0], inst)
    assert reason is not None and "SF-CSR" in reason
    model, dense = make_mvau(sparse_weights(0), weight_format="dense")
    assert uncovered_variant(model.graph.node[0], dense) is None


# Short indices: a weight is stored with the place of its input word in a window

# PE, SIMD of the tests with short indices: 16 input words per input vector
SHORT_PE, SHORT_SIMD = 4, 2


def lane_weights(seed: int, n: int = 1, m: int = 4, stride: int = 4) -> np.ndarray:
    """Return weights of shape (MW, MH) that keep N of every M of the inputs
    ``l, l + stride, l + 2 * stride, ...`` of every output."""
    rng = np.random.default_rng(seed)
    values = rng.integers(1, 8, size=(MH, MW)) * rng.choice([-1, 1], size=(MH, MW))
    score = rng.random((MH, MW // stride // m, m, stride))
    keep = score.argsort(axis=2).argsort(axis=2) < n
    return (values * keep.reshape(MH, MW)).T.astype(np.float32)


@pytest.mark.fpgadataflow
def test_sfcsr_short_index_shortens_the_weight_memory_words(finn_test_seed: int) -> None:
    """Weights with N:M sparsity along the lanes are indexed within windows of
    M * stride / SIMD input words, which takes the same beats and shorter words."""
    weights = lane_weights(finn_test_seed)
    input_words = MW // SHORT_SIMD
    model, plain = make_mvau(weights, PE=SHORT_PE, SIMD=SHORT_SIMD)
    plain.prepare_sfcsr(model)
    model, inst = make_mvau(weights, PE=SHORT_PE, SIMD=SHORT_SIMD, sfcsr_short_index=1)
    # before the beats are counted: the dense schedule and indices among all input words
    assert inst.get_instream_width(1) == sfcsr_word_width(SHORT_PE, SHORT_SIMD, input_words, 4)
    inst.prepare_sfcsr(model)
    window = 4 * 4 // SHORT_SIMD
    assert inst.get_nodeattr("sfcsr_window") == window
    assert inst.get_nodeattr("sfcsr_folding") == [SHORT_PE, SHORT_SIMD, 2, 0]
    assert plain.get_nodeattr("sfcsr_window") == 0
    assert inst.get_nodeattr("sfcsr_beats") == plain.get_nodeattr("sfcsr_beats")
    assert inst.memstream_depth() == plain.memstream_depth()
    assert inst.get_exp_cycles() == plain.get_exp_cycles()
    slots = SHORT_PE * SHORT_SIMD
    assert plain.get_instream_width(1) == slots * (4 + sfidx_width(input_words)) + 1
    assert inst.get_instream_width(1) == slots * (4 + sfidx_width(window)) + 1
    assert inst.get_instream_width(1) < plain.get_instream_width(1)
    # the window belongs to the folding it was found for
    inst.set_nodeattr("SIMD", 4)
    assert inst.get_instream_width(1) == sfcsr_word_width(SHORT_PE, 4, MW // 4, 4)
    inst.prepare_sfcsr(model)
    assert inst.get_nodeattr("sfcsr_window") == 4 * 4 // 4


@pytest.mark.fpgadataflow
def test_sfcsr_short_index_is_left_out_for_uneven_weights(finn_test_seed: int) -> None:
    """Weights that are not spread evenly over the windows keep their full indices."""
    # the first half of the inputs of every fourth output only: full slots next to empty ones
    weights = np.zeros((MW, MH), dtype=np.float32)
    weights[: MW // 2, ::4] = sparse_weights(finn_test_seed, density=1.0)[: MW // 2, ::4]
    model, plain = make_mvau(weights, PE=SHORT_PE, SIMD=SHORT_SIMD)
    plain.prepare_sfcsr(model)
    model, inst = make_mvau(weights, PE=SHORT_PE, SIMD=SHORT_SIMD, sfcsr_short_index=1)
    inst.prepare_sfcsr(model)
    budget = max(MW // SHORT_SIMD, plain.get_nodeattr("sfcsr_beats"))
    assert cheapest_sfcsr_window(weights.T, SHORT_PE, SHORT_SIMD, False, budget, 4) == 0
    assert inst.get_nodeattr("sfcsr_window") == 0
    assert inst.get_instream_width(1) == plain.get_instream_width(1)
    assert inst.memstream_depth() == plain.memstream_depth()
    assert inst.node_res_estimation(PART) == plain.node_res_estimation(PART)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("regroup", [0, 1])
def test_sfcsr_short_index_generated_files(
    regroup: int, finn_test_seed: int, tmp_path: Path
) -> None:
    """The weight memory holds the place of every input word in its window, and the wrapper
    tells the core the window and the beats per window."""
    weights = lane_weights(finn_test_seed, n=1, m=4, stride=4)
    model, inst = make_mvau(
        weights, PE=SHORT_PE, SIMD=SHORT_SIMD, sfcsr_short_index=1, sfcsr_regroup=regroup
    )
    inst.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    inst.generate_hdl(model, PART, 5.0)
    window, per_window = 8, 2
    index_bits = sfidx_width(window)
    input_words = MW // SHORT_SIMD

    wrapper = (tmp_path / "mvau_wrapper.v").read_text()
    assert "$" not in wrapper
    assert f".WINDOW({window}), .WINDOW_BEATS({per_window})," in wrapper
    assert f"SFIDX_WIDTH = {index_bits}," in wrapper

    words = [int(line, 16) for line in (tmp_path / "memblock.dat").read_text().split()]
    slots = SHORT_PE * SHORT_SIMD
    groups = MH // SHORT_PE
    assert len(words) == groups * (input_words // window) * per_window
    assert max(words).bit_length() <= slots * (4 + index_bits) + 1
    matrix = np.zeros((MH, MW))
    out_word = sfcsr_row_groups(weights.T, SHORT_PE, SHORT_SIMD)
    for beat, word in enumerate(words):
        group, beat_of_group = divmod(beat, (input_words // window) * per_window)
        assert (word >> (slots * (4 + index_bits))) & 1 == (
            beat_of_group == (input_words // window) * per_window - 1
        )
        for slot in range(slots):
            raw = (word >> (slot * 4)) & 15
            place = (word >> (slots * 4 + slot * index_bits)) & ((1 << index_bits) - 1)
            pe, lane = divmod(slot, SHORT_SIMD)
            row = (out_word[group, pe] if regroup else group) * SHORT_PE + pe
            col = ((beat_of_group // per_window) * window + place) * SHORT_SIMD + lane
            if raw:
                matrix[row, col] = raw - 16 if raw & 8 else raw
    assert np.array_equal(matrix, weights.T)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "simd, stride, window, depth",
    [
        (2, 4, 8, 2 ** (1 + 1 + 3)),  # 16 input words in 2 windows of 8
        (4, 4, 4, 2 ** (1 + 1 + 2)),  # 8 input words in 2 windows of 4
        (1, 2, 8, 2 ** (1 + 2 + 3)),  # 32 input words in 4 windows of 8
    ],
)
def test_sfcsr_short_index_activation_memory(
    simd: int, stride: int, window: int, depth: int, finn_test_seed: int
) -> None:
    """The activation memory is addressed by the window and the place in it."""
    weights = lane_weights(finn_test_seed, n=1, m=4, stride=stride)
    model, inst = make_mvau(weights, PE=SHORT_PE, SIMD=simd, sfcsr_short_index=1)
    inst.prepare_sfcsr(model)
    assert inst.get_nodeattr("sfcsr_window") == window
    assert inst._sfcsr_activation_memory()[0] == depth
    model, plain = make_mvau(weights, PE=SHORT_PE, SIMD=simd)
    plain.prepare_sfcsr(model)
    assert plain._sfcsr_activation_memory()[0] == 2 ** (1 + sfidx_width(MW // simd))


@pytest.mark.fpgadataflow
def test_sfcsr_windows_offer_narrow_and_shallow_weight_memories(finn_test_seed: int) -> None:
    """The windows on offer get longer as the beats fall, stay within the budget and have
    shorter indices than those among all input words. The one that takes the fewest bits is
    among them, and a layer stores its weights within the one that it is given."""
    weights = lane_weights(finn_test_seed, n=1, m=4, stride=2)
    kept = np.ascontiguousarray(weights.T).reshape(MH, MW // 2 // 4, 4, 2)
    kept = kept * (np.random.default_rng(finn_test_seed).random((MH, MW // 2 // 4, 1, 2)) < 0.6)
    weights = np.ascontiguousarray(kept.reshape(MH, MW).T).astype(weights.dtype)
    pe, simd = 1, 2
    input_words = MW // simd
    budget = MH * input_words
    windows = sfcsr_windows(weights.T, pe, simd, budget)
    assert len(windows) > 1 and windows == sorted(windows)
    beats = [sfcsr_window_beats(weights.T, pe, simd, window) for window in windows]
    assert beats == sorted(beats, reverse=True) and len(set(beats)) == len(beats)
    assert all(sfidx_width(window) < sfidx_width(input_words) for window in windows)
    assert sfcsr_windows(weights.T, pe, simd, beats[-1]) == windows[-1:]
    assert sfcsr_windows(weights.T, pe, simd, beats[-1] - 1) == []
    assert cheapest_sfcsr_window(weights.T, pe, simd, False, budget, 4) in (0, *windows)
    plain_beats = int(sfcsr_group_beats(weights.T, pe, simd).sum())
    for window, expected in zip([0, *windows], [plain_beats, *beats], strict=True):
        model, inst = make_mvau(weights, PE=pe, SIMD=simd, sfcsr_short_index=2, sfcsr_window=window)
        inst.prepare_sfcsr(model)
        assert inst.get_nodeattr("sfcsr_window") == window
        assert inst.get_nodeattr("sfcsr_folding") == [pe, simd, 4, window]
        assert inst.get_nodeattr("sfcsr_beats") == inst.memstream_depth() == expected
        index_bits = sfidx_width(window or input_words)
        assert (
            inst.get_instream_width(1)
            == pe * simd * (inst.get_input_datatype(1).bitwidth() + index_bits) + 1
        )


@pytest.mark.fpgadataflow
def test_sfcsr_short_index_takes_more_beats_within_its_budget(finn_test_seed: int) -> None:
    """Weights that do not fill every window are indexed within windows if the beats that
    costs stay within the input words or sfcsr_max_beats, and take fewer bits."""
    weights = lane_weights(finn_test_seed, n=1, m=4, stride=2)
    kept = np.ascontiguousarray(weights.T).reshape(MH, MW // 2 // 4, 4, 2)
    for row in range(4):  # the first outputs have lost the weights of one group per lane
        for lane in range(2):
            kept[row, (row + lane) % 4, :, lane] = 0
    weights = np.ascontiguousarray(kept.reshape(MH, MW).T)
    pe, simd = 1, 2
    input_words = MW // simd
    model, plain = make_mvau(weights, PE=pe, SIMD=simd)
    plain.prepare_sfcsr(model)
    windowed = sfcsr_window_beats(weights.T, pe, simd, 4)
    assert windowed == MH * input_words // 4
    assert input_words < plain.get_nodeattr("sfcsr_beats") == windowed - 4
    # without a budget beyond the input words the beats are not raised
    model, inst = make_mvau(weights, PE=pe, SIMD=simd, sfcsr_short_index=1)
    inst.prepare_sfcsr(model)
    assert inst.get_nodeattr("sfcsr_window") == 0
    assert inst.get_nodeattr("sfcsr_beats") == plain.get_nodeattr("sfcsr_beats")
    model, inst = make_mvau(
        weights, PE=pe, SIMD=simd, sfcsr_short_index=1, sfcsr_max_beats=windowed
    )
    inst.prepare_sfcsr(model)
    assert inst.get_nodeattr("sfcsr_window") == 4
    assert inst.get_nodeattr("sfcsr_beats") == windowed
    assert inst.get_nodeattr("sfcsr_folding") == [pe, simd, 2, windowed]
    assert inst.memstream_depth() == inst.get_exp_cycles() == windowed
    plain_bits = plain.memstream_depth() * plain.get_instream_width(1)
    assert inst.memstream_depth() * inst.get_instream_width(1) < plain_bits


# PE, SIMD of the tests with reordered inputs: 1:4 weights of stride 2 at SIMD 8
REORDER_PE, REORDER_SIMD, REORDER = 4, 8, [2, 4]


@pytest.mark.fpgadataflow
def test_sfcsr_reorder_keeps_the_slots_full(finn_test_seed: int) -> None:
    """1:4 weights of stride 2 leave slots idle at SIMD 8 in their order; with the inputs
    reordered every row group takes a quarter of the input words and every slot is full."""
    weights = lane_weights(finn_test_seed, n=1, m=4, stride=2)
    model, plain = make_mvau(weights, PE=REORDER_PE, SIMD=REORDER_SIMD)
    plain.prepare_sfcsr(model)
    model, inst = make_mvau(weights, PE=REORDER_PE, SIMD=REORDER_SIMD, sfcsr_reorder=REORDER)
    order = lane_block_order(MW, REORDER_SIMD, *REORDER)
    assert np.array_equal(inst.sfcsr_input_order(), order)
    assert plain.sfcsr_input_order() is None
    inst.prepare_sfcsr(model)
    full = (MH // REORDER_PE) * (MW // REORDER_SIMD) // 4
    assert inst.get_nodeattr("sfcsr_beats") == full < plain.get_nodeattr("sfcsr_beats")
    assert inst.get_nodeattr("sfcsr_folding") == [REORDER_PE, REORDER_SIMD, 3, *REORDER]
    assert np.count_nonzero(weights) == full * REORDER_PE * REORDER_SIMD
    # the core stores the weights of the reordered inputs
    assert np.array_equal(decode_sfcsr(inst._sfcsr_weights(model)), weights.T[:, order])
    # the count belongs to the order it was made for
    inst.set_nodeattr("sfcsr_reorder", [])
    assert inst.get_exp_cycles() == inst.calc_wmem()


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "reorder, simd",
    [([3, 4], 8), ([2, 8], 8), ([2], 8), ([0, 4], 8), ([2, 4], 16)],
)
def test_sfcsr_reorder_rejects_what_the_folding_does_not_fit(reorder: list[int], simd: int) -> None:
    """The lanes per block have to divide SIMD, and the windows the input words."""
    weights = lane_weights(0, n=1, m=4, stride=2)
    model, inst = make_mvau(weights, PE=REORDER_PE, SIMD=simd, sfcsr_reorder=reorder)
    with pytest.raises(FINNUserError, match="sfcsr_reorder|reordered"):
        inst.prepare_sfcsr(model)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("reorder", [[], REORDER])
def test_sfcsr_reorder_generated_files(
    reorder: list[int], finn_test_seed: int, tmp_path: Path
) -> None:
    """The wrapper tells the core how to reorder its inputs, and the weight memory holds the
    weights of the reordered inputs."""
    weights = lane_weights(finn_test_seed, n=1, m=4, stride=2)
    extra = {"sfcsr_reorder": reorder} if reorder else {}  # an attribute is never an empty list
    model, inst = make_mvau(weights, PE=REORDER_PE, SIMD=REORDER_SIMD, **extra)
    inst.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    inst.generate_hdl(model, PART, 5.0)
    wrapper = (tmp_path / "mvau_wrapper.v").read_text()
    assert "$" not in wrapper
    stride, words = reorder or (0, 1)
    assert f".REORDER_STRIDE({stride}), .REORDER_WORDS({words})" in wrapper
    stored = read_weight_memory(tmp_path / "memblock.dat", REORDER_PE, REORDER_SIMD, 4)
    order = lane_block_order(MW, REORDER_SIMD, *reorder) if reorder else np.arange(MW)
    assert np.array_equal(decode_sfcsr(stored), weights.T[:, order])


@pytest.mark.fpgadataflow
def test_sfcsr_reorder_resource_estimates(
    finn_test_seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reordering adds its buffer to the LUT estimate and nothing else."""
    weights = lane_weights(finn_test_seed, n=1, m=4, stride=2)
    model, inst = make_mvau(weights, PE=REORDER_PE, SIMD=REORDER_SIMD, sfcsr_reorder=REORDER)
    inst.prepare_sfcsr(model)
    with_buffer = inst.node_res_estimation(PART)
    monkeypatch.setattr(inst, "_sfcsr_reorder", lambda: None)
    without_buffer = inst.node_res_estimation(PART)
    buffer_luts = int(REORDER[1] * REORDER_SIMD * 4 * SFCSR_LUT_PER_REORDER_BIT)
    assert with_buffer["LUT"] - without_buffer["LUT"] == buffer_luts
    assert {k: v for k, v in with_buffer.items() if k != "LUT"} == {
        k: v for k, v in without_buffer.items() if k != "LUT"
    }

"""Tests for fusing chains of fully unrolled layers into one adder graph."""

import pytest

import copy
import itertools
import json
import numpy as np
import qonnx.core.onnx_exec as oxe
import torch
from brevitas.export import export_qonnx
from collections.abc import Iterator
from onnx import TensorProto, helper
from pathlib import Path
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.cleanup import cleanup_model

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.custom_op.fpgadataflow.rtl.da_codegen import (
    FusedLayer,
    build_fused_core,
    fused_cost_estimate,
    threshold_shifts,
)
from finn.transformation.fpgadataflow.fuse_unrolled_layers import (
    FuseUnrolledLayers,
    UnrollFusedSegments,
    _Stage,
)
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.specialize_layers import lut_equivalents
from finn.util.basic import make_build_dir, robust_rmtree
from tests.fpgadataflow.test_specialize_sparse_mvau import PART, PrunedMLP


def spaced_thresholds(channels: int, steps: int, step: int, seed: int = 0) -> np.ndarray:
    """Return thresholds that are equally spaced by ``step`` from a random offset per channel,
    shifted by a half so that the hardware has to round them."""
    rng = np.random.default_rng(seed)
    offset = rng.integers(-24, 24, (channels, 1))
    return (offset + np.arange(steps)[None] * step - 0.5).astype(np.float32)


def reference(layers: list[FusedLayer], x: np.ndarray, idt: str) -> np.ndarray:
    """Return the FINN-encoded outputs of the layers for FINN-encoded inputs."""
    v = 2.0 * x - 1 if idt == "BIPOLAR" else x.astype(np.float64)
    for layer in layers:
        if layer.kind == "matmul":
            v = v @ layer.params
        elif layer.kind == "add":
            v = v + layer.params
        else:
            t = np.broadcast_to(layer.params, (v.shape[1], layer.params.shape[-1]))
            v = (v[:, :, None] >= t[None]).sum(axis=2) + layer.act_val
            if layer.odt == DataType["BIPOLAR"]:
                v = 2 * v - 1
    if layers[-1].kind == "threshold" and layers[-1].odt == DataType["BIPOLAR"]:
        v = (v + 1) / 2  # a BIPOLAR output travels as a bit
    return v


def random_matrix(rows: int, cols: int, density: float, seed: int) -> np.ndarray:
    """Return random 4-bit weights with the given fraction of nonzeros."""
    rng = np.random.default_rng(seed)
    return (rng.integers(-7, 8, (rows, cols)) * (rng.random((rows, cols)) < density)).astype(
        np.float32
    )


# (input datatype, layers, output datatype): chains of different shapes
CHAINS = {
    "mlp_shift": (
        "INT4",
        lambda: [
            FusedLayer("matmul", random_matrix(16, 24, 0.5, 0)),
            FusedLayer("threshold", spaced_thresholds(24, 15, 4), 0, DataType["UINT4"]),
            FusedLayer("matmul", random_matrix(24, 5, 0.5, 1)),
        ],
        "INT16",
    ),
    "signed_activation": (
        "UINT4",
        lambda: [
            FusedLayer("matmul", random_matrix(16, 24, 0.5, 2)),
            FusedLayer("threshold", spaced_thresholds(24, 15, 8, 1), -8, DataType["INT4"]),
            FusedLayer("matmul", random_matrix(24, 5, 0.5, 3)),
        ],
        "INT16",
    ),
    "uneven_thresholds": (
        "INT4",
        lambda: [
            FusedLayer("matmul", random_matrix(16, 24, 0.5, 4)),
            FusedLayer(
                "threshold",
                np.sort(np.random.default_rng(5).integers(-40, 40, (24, 7)), axis=1).astype(
                    np.float32
                ),
                0,
                DataType["UINT3"],
            ),
            FusedLayer("matmul", random_matrix(24, 5, 0.5, 6)),
            FusedLayer("threshold", spaced_thresholds(5, 3, 16, 7), 0, DataType["UINT2"]),
        ],
        "UINT2",
    ),
    "bipolar": (
        "BIPOLAR",
        lambda: [
            FusedLayer("matmul", random_matrix(16, 24, 0.7, 8)),
            FusedLayer("threshold", np.zeros((1, 1), dtype=np.float32), 0, DataType["BIPOLAR"]),
            FusedLayer("matmul", random_matrix(24, 8, 0.7, 9)),
            FusedLayer("threshold", np.full((8, 1), 2, dtype=np.float32), 0, DataType["BIPOLAR"]),
        ],
        "BIPOLAR",
    ),
}


@pytest.mark.util
def test_threshold_shifts_finds_power_of_two_steps() -> None:
    assert np.array_equal(threshold_shifts(spaced_thresholds(4, 15, 4)), [2, 2, 2, 2])
    mixed = np.concatenate([spaced_thresholds(2, 7, 1), spaced_thresholds(2, 7, 8)])
    assert np.array_equal(threshold_shifts(mixed), [0, 0, 3, 3])
    assert threshold_shifts(spaced_thresholds(4, 15, 3)) is None  # not a power of two
    assert threshold_shifts(spaced_thresholds(4, 14, 4)) is None  # not 2**b - 1 steps
    assert threshold_shifts(spaced_thresholds(4, 1, 4)) is None  # a comparator is enough
    uneven = spaced_thresholds(1, 7, 4)
    uneven[0, 3] += 1
    assert threshold_shifts(uneven) is None


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("chain", CHAINS.keys())
@pytest.mark.parametrize("act_mode", ["auto", "compare"])
def test_fused_core_computes_the_layers(chain: str, act_mode: str) -> None:
    idt, make_layers, odt = CHAINS[chain]
    layers = make_layers()
    mw = layers[0].params.shape[0]
    core = build_fused_core(
        layers, DataType[idt], DataType[odt], mw, f"fused_{chain}", clk_ns=5.0, act_mode=act_mode
    )
    rng = np.random.default_rng(10)
    dt = DataType[idt]
    lo, hi = (0, 1) if idt == "BIPOLAR" else (dt.min(), dt.max())
    x = rng.integers(lo, hi + 1, (2000, mw)).astype(np.float64)
    assert np.array_equal(core.golden(x), reference(layers, x, idt))
    # threshold layers become shifts exactly where their thresholds allow it
    thresholds = [layer for layer in layers if layer.kind == "threshold"]
    assert core.act_modes == [
        "shift" if act_mode == "auto" and threshold_shifts(layer.params) is not None else "compare"
        for layer in thresholds
    ]
    assert core.mw == mw and core.latency_cycles >= 1
    assert all(name.startswith(f"fused_{chain}") for name in core.files)


@pytest.mark.fpgadataflow
def test_shifts_are_cheaper_than_comparators() -> None:
    layers = CHAINS["mlp_shift"][1]()
    shift = fused_cost_estimate(layers, DataType["INT4"], 16, act_mode="auto")
    compare = fused_cost_estimate(layers, DataType["INT4"], 16, act_mode="compare")
    assert shift["act_modes"] == ["shift"] and compare["act_modes"] == ["compare"]
    assert shift["da_depth"] < compare["da_depth"]


@pytest.fixture
def build_dir() -> Iterator[Path]:
    """Provide a scratch directory for a build."""
    path = make_build_dir("test_fuse_unrolled_layers_")
    yield Path(path)
    robust_rmtree(path)


def export_mlp(directory: Path) -> Path:
    """Export the pruned MLP of the sparse MVAU tests without a TopK at its end."""
    torch.manual_seed(0)
    network = PrunedMLP().eval()
    generator = torch.Generator().manual_seed(1)
    for name, amount in {"fc1": 0.9, "fc2": 0.5}.items():
        weight = getattr(network, name).weight
        weight.data *= torch.rand(weight.shape, generator=generator) >= amount
    raw = directory / "mlp_raw.onnx"
    export_qonnx(network, torch.zeros(1, 64), str(raw))
    model = cleanup_model(ModelWrapper(str(raw)))
    model.set_tensor_datatype(model.graph.input[0].name, DataType["UINT4"])
    model.save(str(directory / "mlp.onnx"))
    return directory / "mlp.onnx"


def build_mlp(build_dir: Path, folding: dict, **options: object) -> tuple[ModelWrapper, Path]:
    """Build the MLP to its estimates with the folding and return the dataflow model before
    and after the folding steps, and the report directory."""
    build_dir.mkdir(parents=True, exist_ok=True)
    folding_config_file = build_dir / "folding_config.json"
    folding_config_file.write_text(json.dumps({"Defaults": {}, **folding}))
    cfg = DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=5.0,
        fpga_part=PART,
        standalone_thresholds=True,
        folding_config_file=folding_config_file,
        steps=build_cfg.estimate_only_dataflow_steps,
        generate_outputs=[build_cfg.DataflowOutputType.ESTIMATE_REPORTS],
        save_intermediate_models=True,
        enable_da_mvau=True,
        **options,
    )
    assert build.build_dataflow_cfg(str(export_mlp(build_dir)), cfg) == 0
    intermediate = build_dir / "output" / "intermediate_models"
    return (
        ModelWrapper(str(intermediate / "step_generate_estimate_reports.onnx")),
        build_dir / "output" / "report",
    )


UNROLLED = {
    "MVAU_rtl_0": {"PE": 32, "SIMD": 64},
    "MVAU_rtl_1": {"PE": 16, "SIMD": 32},
    "MVAU_rtl_2": {"PE": 10, "SIMD": 16},
}


def without_output_scale(model: ModelWrapper) -> ModelWrapper:
    """Return the model without the multiplication by the output scale at its end, which
    FINN+ maps to an HLS node that Python cannot execute."""
    model = ModelWrapper(copy.deepcopy(model.model))
    last = model.graph.node[-1]
    if last.op_type.startswith("ElementwiseMul"):
        tensor = last.input[0]
        shape = model.get_tensor_shape(tensor)
        model.graph.node.remove(last)
        model.graph.output.remove(model.graph.output[0])
        for vi in [vi for vi in model.graph.value_info if vi.name == tensor]:
            model.graph.value_info.remove(vi)
        model.graph.output.append(helper.make_tensor_value_info(tensor, TensorProto.FLOAT, shape))
    return model


def op_types(model: ModelWrapper) -> list[str]:
    """Return the op types of the nodes of a dataflow model without its output scale."""
    return [n.op_type for n in without_output_scale(model).graph.node]


def run(model: ModelWrapper, x: np.ndarray) -> np.ndarray:
    """Execute a dataflow model without its output scale in Python."""
    model = without_output_scale(model).transform(SetExecMode("cppsim"))
    name = model.graph.input[0].name
    return oxe.execute_onnx(model, {name: x})[model.graph.output[0].name]


@pytest.mark.fpgadataflow
def test_build_fuses_the_unrolled_mlp(build_dir: Path) -> None:
    unfused, _ = build_mlp(build_dir / "a", UNROLLED)
    fused, report_dir = build_mlp(build_dir / "b", UNROLLED, fuse_unrolled_layers=True)
    assert op_types(unfused).count("MVAU_rtl") == 3
    assert op_types(fused) == ["FusedLayers_rtl"]
    inst = getCustomOp(fused.graph.node[0])
    assert list(inst.get_nodeattr("layer_kinds")) == ["matmul", "threshold"] * 2 + ["matmul"]
    assert len(inst.get_nodeattr("fused_nodes")) == 5
    assert inst.get_nodeattr("da_cost") > 0 and inst.get_exp_cycles() == 1
    report = json.loads((report_dir / "fused_layers.json").read_text())
    assert report[fused.graph.node[0].name]["layer_kinds"] == list(inst.get_nodeattr("layer_kinds"))
    # the fused node computes what the layers did
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.integers(0, 16, (1, 64)).astype(np.float32)
        assert np.array_equal(run(fused, x), run(unfused, x))
    # and its adder graph computes the same, bit for bit
    layers = inst.get_layers(fused)
    x = rng.integers(0, 16, (500, 64)).astype(np.float64)
    core = build_fused_core(
        layers, inst.get_input_datatype(), inst.get_output_datatype(), 64, "check", clk_ns=5.0
    )
    assert np.array_equal(core.golden(x), reference(layers, x, "UINT4"))


@pytest.mark.fpgadataflow
def test_fusion_stops_at_a_folded_layer(build_dir: Path) -> None:
    folding = {**UNROLLED, "MVAU_rtl_2": {"PE": 2, "SIMD": 16}}
    fused, _ = build_mlp(build_dir, folding, fuse_unrolled_layers=True)
    assert op_types(fused) == ["FusedLayers_rtl", "MVAU_rtl"]
    assert getCustomOp(fused.graph.node[1]).get_nodeattr("mem_mode") != "internal_embedded"
    assert list(getCustomOp(fused.graph.node[0]).get_nodeattr("layer_kinds")) == [
        "matmul",
        "threshold",
        "matmul",
        "threshold",
    ]


@pytest.mark.fpgadataflow
def test_fuse_unrolled_layers_leaves_lone_layers(build_dir: Path) -> None:
    # the middle layer folded: the first layer still fuses with its thresholds, the last
    # one stays alone, behind the thresholds of the folded layer
    folding = {**UNROLLED, "MVAU_rtl_1": {"PE": 2, "SIMD": 8}}
    unfused, _ = build_mlp(build_dir / "a", folding)
    fused, _ = build_mlp(build_dir / "b", folding, fuse_unrolled_layers=True)
    assert op_types(fused) == ["FusedLayers_rtl", "MVAU_rtl", "Thresholding_rtl", "MVAU_rtl"]
    assert getCustomOp(fused.graph.node[3]).get_nodeattr("mem_mode") == "internal_embedded"
    # a second pass changes nothing
    again = fused.transform(FuseUnrolledLayers())
    assert [n.op_type for n in again.graph.node] == [n.op_type for n in fused.graph.node]
    rng = np.random.default_rng(1)
    x = rng.integers(0, 16, (1, 64)).astype(np.float32)
    assert np.array_equal(run(fused, x), run(unfused, x))


@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.parametrize("act_mode", ["auto", "compare"])
def test_fused_node_rtlsim(act_mode: str, build_dir: Path) -> None:
    """The RTL simulation of the fused MLP computes what the layers did, one input vector
    per cycle after the latency of its pipeline."""
    from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
    from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
    from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim

    unfused, _ = build_mlp(build_dir / "a", UNROLLED)
    fused, _ = build_mlp(build_dir / "b", UNROLLED, fuse_unrolled_layers=True)
    fused = without_output_scale(fused)
    getCustomOp(fused.graph.node[0]).set_nodeattr("act_mode", act_mode)
    fused = fused.transform(SetExecMode("rtlsim"))
    fused = fused.transform(PrepareIP(PART, 5.0))
    fused = fused.transform(HLSSynthIP())
    fused = fused.transform(PrepareRTLSim())
    node = fused.graph.node[0]
    inst = getCustomOp(node)
    kinds = inst.get_nodeattr("layer_kinds")
    assert list(inst.get_nodeattr("act_modes")) == [
        "shift"
        if act_mode == "auto" and threshold_shifts(fused.get_initializer(t)) is not None
        else "compare"
        for t, kind in zip(node.input[1:], kinds, strict=True)
        if kind == "threshold"
    ]
    rng = np.random.default_rng(2)
    name = fused.graph.input[0].name
    for _ in range(3):
        x = rng.integers(0, 16, (1, 64)).astype(np.float32)
        got = oxe.execute_onnx(fused, {name: x})[fused.graph.output[0].name]
        assert np.array_equal(got, run(unfused, x))
    latency = inst.get_nodeattr("da_latency_cycles")
    assert 0 < inst.get_nodeattr("cycles_rtlsim") <= latency + 8


def chain_cost(chain: list[_Stage], unrolled: tuple[bool, ...]) -> float:
    """Return the cost of a chain for a given choice: folded stages as they are, fused runs with
    the streams at their two ends."""
    cost = 0.0
    for i, (stage, unroll) in enumerate(zip(chain, unrolled, strict=True)):
        if not unroll:
            cost += stage.folded
            continue
        cost += stage.fused
        cost += 0 if i > 0 and unrolled[i - 1] else stage.in_bits
        cost += 0 if i + 1 < len(chain) and unrolled[i + 1] else stage.out_bits
    return cost


@pytest.mark.parametrize("seed", range(20))
def test_choice_of_fused_runs_is_the_cheapest(seed: int) -> None:
    """The pass over the chain finds what trying every choice finds."""
    rng = np.random.default_rng(seed)
    chain = [
        _Stage(
            [],
            folded=float(rng.integers(50, 400)),
            fused=float("inf") if rng.random() < 0.2 else float(rng.integers(20, 400)),
            in_bits=int(rng.integers(1, 200)),
            out_bits=int(rng.integers(1, 200)),
        )
        for _ in range(int(rng.integers(1, 8)))
    ]
    unrolled, cost = UnrollFusedSegments.choose(chain)
    choices = itertools.product([False, True], repeat=len(chain))
    assert cost == pytest.approx(min(chain_cost(chain, choice) for choice in choices))
    assert chain_cost(chain, tuple(unrolled)) == pytest.approx(cost)


def test_streams_between_fused_stages_are_free() -> None:
    """No stage is worth unrolling alone because of its streams, all together are."""
    stage = _Stage([], folded=100, fused=60, in_bits=30, out_bits=30)
    assert UnrollFusedSegments.choose([stage]) == ([False], 100)
    assert UnrollFusedSegments.choose([stage] * 3) == ([True] * 3, 240)


@pytest.mark.fpgadataflow
def test_unrolling_by_the_cost_of_the_fused_graph(build_dir: Path) -> None:
    """At this throughput the last layer, dense and small, stays folded if it is compared on
    its own, but is cheaper as the end of the fused graph of the layers before it, which also
    saves the stream between them."""

    def build_for_fps(directory: Path, by_fused_cost: bool) -> tuple[ModelWrapper, float]:
        directory.mkdir(parents=True)
        cfg = DataflowBuildConfig(
            output_dir=str(directory / "output"),
            synth_clk_period_ns=5.0,
            fpga_part=PART,
            standalone_thresholds=True,
            target_fps=15_000_000,
            mvau_wwidth_max=10000,
            steps=build_cfg.estimate_only_dataflow_steps,
            generate_outputs=[build_cfg.DataflowOutputType.ESTIMATE_REPORTS],
            save_intermediate_models=True,
            enable_da_mvau=True,
            da_mvau_unroll=True,
            enable_sparse_mvau=True,
            fuse_unrolled_layers=True,
            da_mvau_unroll_fused=by_fused_cost,
        )
        assert build.build_dataflow_cfg(str(export_mlp(directory)), cfg) == 0
        output = directory / "output"
        model = output / "intermediate_models" / "step_generate_estimate_reports.onnx"
        total = json.loads((output / "report" / "estimate_layer_resources.json").read_text())
        wrapper = ModelWrapper(str(model))
        streams = sum(
            inst.get_instream_width(0) + inst.get_outstream_width(0)
            for inst in map(getCustomOp, wrapper.graph.node)
        )
        return wrapper, lut_equivalents(total["total"]) + streams

    single, single_cost = build_for_fps(build_dir / "a", False)
    fused, fused_cost = build_for_fps(build_dir / "b", True)
    assert op_types(single) == ["FusedLayers_rtl", "MVAU_rtl"]
    assert op_types(fused) == ["FusedLayers_rtl"]
    # the bit widths are minimized after the choice, which changes the estimates a little
    assert fused_cost < 1.01 * single_cost
    rng = np.random.default_rng(3)
    for _ in range(3):
        x = rng.integers(0, 16, (1, 64)).astype(np.float32)
        assert np.array_equal(run(fused, x), run(single, x))


def bias_model(bias: np.ndarray) -> ModelWrapper:
    """Return an MVAU on the distributed-arithmetic core with a constant addition behind it."""
    weights = random_matrix(16, 8, 0.4, 5).astype(np.float32)
    info = helper.make_tensor_value_info
    mvau = helper.make_node(
        "MVAU_rtl",
        ["inp", "weights"],
        ["product"],
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        MW=16,
        MH=8,
        SIMD=16,
        PE=8,
        inputDataType="UINT4",
        weightDataType="INT4",
        outputDataType="INT12",
        ActVal=0,
        binaryXnorMode=0,
        noActivation=1,
        mem_mode="internal_embedded",
        resType="lut",
        numInputVectors=[1],
    )
    add = helper.make_node(
        "ElementwiseAdd_hls",
        ["product", "bias"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow.hls",
        backend="fpgadataflow",
        lhs_dtype="INT12",
        rhs_dtype="INT8",
        out_dtype="INT13",
        lhs_shape=[1, 8],
        rhs_shape=list(bias.shape),
        out_shape=[1, 8],
        rhs_style="const",
        PE=2,
    )
    graph = helper.make_graph(
        [mvau, add],
        "bias",
        [info("inp", TensorProto.FLOAT, [1, 16])],
        [info("outp", TensorProto.FLOAT, [1, 8])],
        value_info=[info("product", TensorProto.FLOAT, [1, 8])],
    )
    model = ModelWrapper(helper.make_model(graph))
    model.set_initializer("weights", weights)
    model.set_initializer("bias", bias.astype(np.float32))
    for tensor, dtype in {
        "inp": "UINT4",
        "weights": "INT4",
        "bias": "INT8",
        "product": "INT12",
        "outp": "INT13",
    }.items():
        model.set_tensor_datatype(tensor, DataType[dtype])
    return model


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("shape", [(8,), (1, 8), (1,)])
def test_a_constant_bias_is_fused(shape: tuple[int, ...]) -> None:
    """The bias behind the last matrix becomes part of the adder graph."""
    bias = np.random.default_rng(6).integers(-100, 100, shape)
    model = bias_model(bias)
    weights = model.get_initializer("weights")
    fused = model.transform(FuseUnrolledLayers(clk_ns=5.0))
    assert [n.op_type for n in fused.graph.node] == ["FusedLayers_rtl"]
    inst = getCustomOp(fused.graph.node[0])
    assert list(inst.get_nodeattr("layer_kinds")) == ["matmul", "add"]
    assert inst.get_output_datatype() == DataType["INT13"]
    x = np.random.default_rng(7).integers(0, 16, (200, 16)).astype(np.float64)
    expected = x @ weights + bias.reshape(-1)
    core = build_fused_core(
        inst.get_layers(fused), DataType["UINT4"], DataType["INT13"], 16, "bias", clk_ns=5.0
    )
    assert np.array_equal(core.golden(x), expected)
    one = {"inp": x[:1].astype(np.float32)}
    got = oxe.execute_onnx(fused.transform(SetExecMode("cppsim")), one)["outp"]
    assert np.array_equal(got, expected[:1])


@pytest.mark.fpgadataflow
def test_a_bias_per_pixel_is_not_fused() -> None:
    """Only constants per channel can join the adder graph of every input vector."""
    model = bias_model(np.zeros((1, 8)))
    getCustomOp(model.graph.node[1]).set_nodeattr("lhs_shape", [2, 8])
    fused = model.transform(FuseUnrolledLayers(clk_ns=5.0))
    assert [n.op_type for n in fused.graph.node] == ["MVAU_rtl", "ElementwiseAdd_hls"]

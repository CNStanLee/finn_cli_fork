"""Tests for the build option ``enable_sparse_mvau``: the ``SpecializeSparseMVAU``
transformation, its place in ``step_apply_folding_config`` and a build of a pruned network.
"""

import pytest

import json
import numpy as np
import qonnx.core.onnx_exec as oxe
import torch
from brevitas.export import export_qonnx
from brevitas.nn import QuantLinear, QuantReLU
from collections.abc import Iterator
from pathlib import Path
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.insert_topk import InsertTopK
from qonnx.util.cleanup import cleanup_model
from torch import nn

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.builder.build_dataflow_steps import step_apply_folding_config
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.minimize_accumulator_width import MinimizeAccumulatorWidth
from finn.transformation.fpgadataflow.minimize_weight_bit_width import MinimizeWeightBitWidth
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.specialize_layers import (
    SpecializeDAMVAU,
    SpecializeLayers,
    SpecializeSparseMVAU,
)
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.sfcsr import sfcsr_group_beats
from tests.fpgadataflow.test_fpgadataflow_mvau import make_single_fclayer_modelwrapper

PART = "xczu7ev-ffvc1156-2-e"
MW, MH = 64, 32
PE, SIMD = 4, 8
DENSE_STEPS = (MH // PE) * (MW // SIMD)


def sparse_weights(density: float = 0.1, seed: int = 0) -> np.ndarray:
    """Return random INT4 weights of shape (MW, MH) with the given fraction of nonzeros."""
    rng = np.random.default_rng(seed)
    values = rng.integers(1, 8, size=(MW, MH)) * rng.choice([-1, 1], size=(MW, MH))
    return (values * (rng.random((MW, MH)) < density)).astype(np.float32)


def make_layer(
    weights: np.ndarray,
    impl: str = "hls",
    pe: int = PE,
    simd: int = SIMD,
    idt: str = "UINT4",
    wdt: str = "INT4",
    act: bool = False,
    **attrs: int | str,
) -> ModelWrapper:
    """Return a model with a single folded MVAU of the given implementation style."""
    odt, thresholds, tdt = DataType["INT32"], None, None
    if act:
        odt, tdt = DataType["INT4"], DataType["INT32"]
        rng = np.random.default_rng(1)
        thresholds = np.sort(rng.integers(-64, 64, (MH, 15)).astype(np.float32), axis=1)
    model = make_single_fclayer_modelwrapper(
        weights, pe, simd, DataType[wdt], DataType[idt], odt, thresholds, tdt
    )
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("preferred_impl_style", impl)
    for name, value in attrs.items():
        inst.set_nodeattr(name, value)
    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(MinimizeAccumulatorWidth())
    model = model.transform(InferDataTypes())
    return model.transform(SpecializeLayers(PART))


def sfcsr_speedup(weights: np.ndarray, pe: int = PE, simd: int = SIMD) -> float:
    """Return how many times fewer cycles the sparse core takes than the dense schedule."""
    beats = int(sfcsr_group_beats(weights.T, pe, simd).sum())
    return ((MH // pe) * (MW // simd)) / max(MW // simd, beats)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("impl", ["hls", "rtl"])
def test_specialize_sparse_mvau_switches_folded_sparse_layer(impl: str) -> None:
    """A folded layer with sparse weights becomes the sparse RTL MVAU with its folding,
    name, connections and weights untouched, whatever its implementation was before."""
    weights = sparse_weights()
    model = make_layer(weights, impl)
    node = model.graph.node[0]
    assert node.op_type == "MVAU_" + impl
    switched = model.transform(SpecializeSparseMVAU())

    new = switched.graph.node[0]
    inst = getCustomOp(new)
    beats = int(sfcsr_group_beats(weights.T, PE, SIMD).sum())
    assert len(switched.graph.node) == 1
    assert (new.op_type, new.domain) == ("MVAU_rtl", "finn.custom_op.fpgadataflow.rtl")
    assert (new.name, list(new.input), list(new.output)) == (
        node.name,
        list(node.input),
        list(node.output),
    )
    assert inst.get_nodeattr("weight_format") == "sfcsr"
    assert inst.get_nodeattr("mem_mode") == "internal_decoupled"
    assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (PE, SIMD)
    assert (inst.get_nodeattr("MW"), inst.get_nodeattr("MH")) == (MW, MH)
    assert inst.get_nodeattr("sfcsr_beats") == beats
    assert inst.get_exp_cycles() == max(MW // SIMD, beats) < DENSE_STEPS
    old = getCustomOp(node)
    for attr in ("inputDataType", "weightDataType", "outputDataType", "noActivation"):
        assert inst.get_nodeattr(attr) == old.get_nodeattr(attr), attr
    assert np.array_equal(switched.get_initializer("weights"), weights)
    # the transformation works on a copy
    assert model.graph.node[0].op_type == "MVAU_" + impl

    # the switched node computes the same as the weight matrix
    switched = switched.transform(SetExecMode("cppsim"))
    x = np.random.default_rng(2).integers(0, 16, (1, MW)).astype(np.float32)
    assert np.array_equal(oxe.execute_onnx(switched, {"inp": x})["outp"], x @ weights)


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_switches_layer_with_bipolar_activations() -> None:
    """A layer with bipolar activations and integer weights, which is never an RTL MVAU
    otherwise, becomes the sparse RTL MVAU as well."""
    weights = sparse_weights()
    model = make_layer(weights, idt="BIPOLAR")
    assert model.graph.node[0].op_type == "MVAU_hls"
    switched = model.transform(SpecializeSparseMVAU())
    inst = getCustomOp(switched.graph.node[0])
    assert switched.graph.node[0].op_type == "MVAU_rtl"
    assert inst.get_nodeattr("weight_format") == "sfcsr"
    assert inst.get_nodeattr("inputDataType") == "BIPOLAR"
    assert inst.get_nodeattr("binaryXnorMode") == 0
    assert inst.get_instream_width(0) == SIMD
    switched = switched.transform(SetExecMode("cppsim"))
    x = np.random.default_rng(3).choice([-1.0, 1.0], size=(1, MW)).astype(np.float32)
    assert np.array_equal(oxe.execute_onnx(switched, {"inp": x})["outp"], x @ weights)


@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.parametrize("idt", ["BIPOLAR", "UINT4"])
def test_specialize_sparse_mvau_rtlsim_of_switched_hls_layer(idt: str) -> None:
    """The RTL simulation of a layer that was switched from the HLS MVAU computes the same
    as the weight matrix, for bipolar activations as for integer ones."""
    weights = sparse_weights()
    model = make_layer(weights, idt=idt)
    assert model.graph.node[0].op_type == "MVAU_hls"
    model = model.transform(SpecializeSparseMVAU())
    assert model.graph.node[0].op_type == "MVAU_rtl"
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(PART, 5.0))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())
    rng = np.random.default_rng(4)
    if idt == "BIPOLAR":
        x = rng.choice([-1.0, 1.0], size=(1, MW)).astype(np.float32)
    else:
        x = rng.integers(0, 16, (1, MW)).astype(np.float32)
    assert np.array_equal(oxe.execute_onnx(model, {"inp": x})["outp"], x @ weights)
    inst = getCustomOp(model.graph.node[0])
    assert 0 < inst.get_nodeattr("cycles_rtlsim") - inst.get_exp_cycles() < MW // SIMD + 24


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_is_idempotent() -> None:
    """A layer that already is the sparse core is left alone."""
    switched = make_layer(sparse_weights()).transform(SpecializeSparseMVAU())
    again, modified = SpecializeSparseMVAU().apply(switched)
    assert not modified
    assert again.graph.node[0] == switched.graph.node[0]


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "kwargs",
    [
        # no zeros: as many beats as dense steps
        {"weights": sparse_weights(density=1.0)},
        # not folded along the outputs: a single row group, which the dense MVAU
        # finishes in MW/SIMD steps as well
        {"weights": sparse_weights(), "pe": MH},
        {"weights": sparse_weights(), "pe": MH, "simd": MW},
        # thresholds inside the MVAU
        {"weights": sparse_weights(), "act": True},
        # weights that are not in an on-chip memory
        {"weights": sparse_weights(), "mem_mode": "internal_embedded"},
        {"weights": sparse_weights(), "mem_mode": "external"},
        # weights that can be rewritten at run time
        {"weights": sparse_weights(), "runtime_writeable_weights": 1},
        # bipolar weights are never zero
        {"weights": np.where(sparse_weights() != 0, 1.0, -1.0), "wdt": "BIPOLAR"},
        {
            "weights": np.where(sparse_weights() != 0, 1.0, -1.0),
            "wdt": "BIPOLAR",
            "idt": "BIPOLAR",
        },
    ],
    ids=[
        "dense_weights",
        "pe_equals_mh",
        "fully_unfolded",
        "fused_thresholds",
        "embedded_weights",
        "external_weights",
        "runtime_writeable_weights",
        "bipolar_weights",
        "xnor_mode",
    ],
)
def test_specialize_sparse_mvau_keeps_layers_that_do_not_profit_or_qualify(kwargs: dict) -> None:
    """Layers that the sparse core would not speed up or cannot implement stay as they are."""
    model = make_layer(**kwargs)
    kept, modified = SpecializeSparseMVAU().apply(model)
    assert not modified
    assert kept.graph.node[0].op_type == "MVAU_hls"
    assert kept.graph.node[0] == model.graph.node[0]


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_keeps_the_distributed_arithmetic_core() -> None:
    """A fully unrolled layer that became the DA core is not touched."""
    model = make_layer(sparse_weights(), "rtl", pe=MH, simd=MW)
    model = model.transform(SpecializeDAMVAU())
    assert getCustomOp(model.graph.node[0]).get_nodeattr("mem_mode") == "internal_embedded"
    kept, modified = SpecializeSparseMVAU(min_speedup=1.0).apply(model)
    assert not modified
    assert getCustomOp(kept.graph.node[0]).get_nodeattr("weight_format") == "dense"


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_min_speedup() -> None:
    """A layer is switched if and only if it reaches the required cycle reduction."""
    weights = sparse_weights()
    speedup = sfcsr_speedup(weights)
    assert 2.0 < speedup < DENSE_STEPS / (MW // SIMD)
    model = make_layer(weights)
    for min_speedup, expected in [
        (1.0, "MVAU_rtl"),
        (2.0, "MVAU_rtl"),
        (speedup, "MVAU_rtl"),
        (speedup + 0.01, "MVAU_hls"),
        (100.0, "MVAU_hls"),
    ]:
        result = model.transform(SpecializeSparseMVAU(min_speedup))
        assert result.graph.node[0].op_type == expected, min_speedup
    # a layer without zeros is exactly as fast, which a required reduction of 1 accepts
    dense = make_layer(sparse_weights(density=1.0))
    assert dense.transform(SpecializeSparseMVAU(1.0)).graph.node[0].op_type == "MVAU_rtl"
    assert dense.transform(SpecializeSparseMVAU(1.01)).graph.node[0].op_type == "MVAU_hls"


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_speedup_is_bounded_by_the_input_words() -> None:
    """With very few weights the input words set the cycles: (MH/PE) times faster at most."""
    weights = np.zeros((MW, MH), dtype=np.float32)
    weights[3, 5] = 2
    weights[40, 17] = -3
    assert sfcsr_speedup(weights) == MH // PE
    switched = make_layer(weights).transform(SpecializeSparseMVAU(MH // PE))
    inst = getCustomOp(switched.graph.node[0])
    assert switched.graph.node[0].op_type == "MVAU_rtl"
    assert inst.get_nodeattr("sfcsr_beats") == MH // PE
    assert inst.get_exp_cycles() == MW // SIMD


@pytest.fixture
def build_dir() -> Iterator[Path]:
    """Provide a scratch directory for a build."""
    path = make_build_dir("test_specialize_sparse_mvau_")
    yield Path(path)
    robust_rmtree(path)


@pytest.mark.fpgadataflow
def test_enable_sparse_mvau_defaults_to_off() -> None:
    """The option is opt-in and requires a twofold cycle reduction by default."""
    cfg = DataflowBuildConfig(output_dir="unused", synth_clk_period_ns=5.0, generate_outputs=[])
    assert cfg.enable_sparse_mvau is False
    assert cfg.sparse_mvau_min_speedup == 2.0


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, "MVAU_hls"),
        ({"enable_sparse_mvau": True}, "MVAU_rtl"),
        ({"enable_sparse_mvau": True, "sparse_mvau_min_speedup": 100.0}, "MVAU_hls"),
        ({"enable_sparse_mvau": False, "sparse_mvau_min_speedup": 1.0}, "MVAU_hls"),
    ],
)
def test_step_apply_folding_config_switches_sparse_layers(
    options: dict, expected: str, build_dir: Path
) -> None:
    """The layers are switched after the folding configuration has been applied."""
    # the model arrives fully folded, its folding comes from the configuration file
    model = make_layer(sparse_weights(), pe=1, simd=1)
    name = model.graph.node[0].name
    folding_config_file = build_dir / "folding_config.json"
    folding_config_file.write_text(json.dumps({"Defaults": {}, name: {"PE": PE, "SIMD": SIMD}}))
    cfg = DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=5.0,
        fpga_part=PART,
        generate_outputs=[],
        folding_config_file=folding_config_file,
        **options,
    )
    model = step_apply_folding_config(model, cfg)
    node = model.graph.node[0]
    inst = getCustomOp(node)
    assert node.op_type == expected
    assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (PE, SIMD)
    if expected == "MVAU_rtl":
        assert inst.get_nodeattr("weight_format") == "sfcsr"
        assert inst.get_nodeattr("sfcsr_folding") == [PE, SIMD]
        assert inst.get_exp_cycles() < DENSE_STEPS
    else:
        assert inst.get_exp_cycles() == DENSE_STEPS


class PrunedMLP(nn.Module):
    """Three 4-bit fully connected layers on UINT4 inputs."""

    def __init__(self) -> None:
        """Create the layers."""
        super().__init__()
        self.fc1 = QuantLinear(64, 32, bias=False, weight_bit_width=4)
        self.act1 = QuantReLU(bit_width=4, return_quant_tensor=True)
        self.fc2 = QuantLinear(32, 16, bias=False, weight_bit_width=4)
        self.act2 = QuantReLU(bit_width=4, return_quant_tensor=True)
        self.fc3 = QuantLinear(16, 10, bias=False, weight_bit_width=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the logits."""
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.fc3(x)


def export_pruned_mlp(directory: Path) -> tuple[Path, Path, Path]:
    """Export a pruned MLP that ends in a TopK, with an input and its expected class.

    About 90 % of the weights of the first layer are zero, 50 % of the second and none of
    the third. Returns the paths of the model, the input and the expected output.
    """
    torch.manual_seed(0)
    network = PrunedMLP().eval()
    # a seed of its own: the pruning mask must not follow the random numbers that
    # initialized the weights, or it would keep the largest weights only
    generator = torch.Generator().manual_seed(1)
    for name, amount in {"fc1": 0.9, "fc2": 0.5}.items():
        weight = getattr(network, name).weight
        weight.data *= torch.rand(weight.shape, generator=generator) >= amount
    x = torch.randint(0, 16, (1, 64), generator=generator).float()
    raw = directory / "pruned_mlp_raw.onnx"
    export_qonnx(network, x, str(raw))
    model = cleanup_model(ModelWrapper(str(raw)))
    model.set_tensor_datatype(model.graph.input[0].name, DataType["UINT4"])
    model = model.transform(InsertTopK(k=1))
    model.save(str(directory / "pruned_mlp.onnx"))
    with torch.no_grad():
        expected = network(x).argmax(dim=1, keepdim=True).numpy().astype(np.float32)
    np.save(directory / "input.npy", x.numpy())
    np.save(directory / "expected_output.npy", expected)
    return directory / "pruned_mlp.onnx", directory / "input.npy", directory / "expected_output.npy"


# the folding of the three layers of the pruned MLP, by the names they get in the build
PRUNED_MLP_FOLDING = {
    "Defaults": {},
    "MVAU_rtl_0": {"PE": 4, "SIMD": 8},
    "MVAU_rtl_1": {"PE": 2, "SIMD": 8},
    "MVAU_rtl_2": {"PE": 1, "SIMD": 2},
}


def pruned_mlp_config(build_dir: Path, **options: object) -> DataflowBuildConfig:
    """Return a build configuration for the pruned MLP with standalone thresholds."""
    folding_config_file = build_dir / "folding_config.json"
    folding_config_file.write_text(json.dumps(PRUNED_MLP_FOLDING))
    return DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=5.0,
        fpga_part=PART,
        standalone_thresholds=True,
        folding_config_file=folding_config_file,
        **options,
    )


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("enable", [False, True])
def test_enable_sparse_mvau_estimate_only_build(enable: bool, build_dir: Path) -> None:
    """In a build only the layer that gets much faster is switched, and the estimates of
    the network follow."""
    model_file, _, _ = export_pruned_mlp(build_dir)
    cfg = pruned_mlp_config(
        build_dir,
        steps=build_cfg.estimate_only_dataflow_steps,
        generate_outputs=[build_cfg.DataflowOutputType.ESTIMATE_REPORTS],
        save_intermediate_models=True,
        enable_sparse_mvau=enable,
    )
    assert build.build_dataflow_cfg(str(model_file), cfg) == 0
    output = build_dir / "output"
    final = ModelWrapper(
        str(output / "intermediate_models" / "step_generate_estimate_reports.onnx")
    )
    formats = {
        node.name: getCustomOp(node).get_nodeattr("weight_format")
        for node in final.graph.node
        if node.op_type == "MVAU_rtl"
    }
    cycles = json.loads((output / "report" / "estimate_layer_cycles.json").read_text())
    performance = json.loads((output / "report" / "estimate_network_performance.json").read_text())
    resources = json.loads((output / "report" / "estimate_layer_resources.json").read_text())
    assert cycles["MVAU_rtl_1"] == (16 // 2) * (32 // 8)
    assert cycles["MVAU_rtl_2"] == (10 // 1) * (16 // 2)
    if enable:
        # 64 dense steps: only the first layer gets at least twice as fast
        assert formats == {"MVAU_rtl_0": "sfcsr", "MVAU_rtl_1": "dense", "MVAU_rtl_2": "dense"}
        first = getCustomOp(final.get_node_from_name("MVAU_rtl_0"))
        weights = final.get_initializer(final.get_node_from_name("MVAU_rtl_0").input[1])
        beats = int(sfcsr_group_beats(weights.T, 4, 8).sum())
        assert first.get_nodeattr("sfcsr_beats") == beats
        assert cycles["MVAU_rtl_0"] == max(8, beats) <= 32
        assert performance["max_cycles_node_name"] == "MVAU_rtl_2"
        assert resources["MVAU_rtl_0"]["DSP"] == 0
    else:
        assert set(formats.values()) == {"dense"}
        assert cycles["MVAU_rtl_0"] == (32 // 4) * (64 // 8)
        assert resources["MVAU_rtl_0"]["DSP"] > 0
    assert performance["max_cycles"] == 80


@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_enable_sparse_mvau_build_to_stitched_ip(build_dir: Path) -> None:
    """A network with a sparse RTL MVAU builds to a stitched IP that computes the same
    as the original network, node by node and as a whole."""
    model_file, input_file, expected_file = export_pruned_mlp(build_dir)
    cfg = pruned_mlp_config(
        build_dir,
        enable_sparse_mvau=True,
        save_intermediate_models=True,
        verify_input_npy=str(input_file),
        verify_expected_output_npy=str(expected_file),
        verify_steps=[
            build_cfg.VerificationStepType.TIDY_UP_PYTHON,
            build_cfg.VerificationStepType.STREAMLINED_PYTHON,
            build_cfg.VerificationStepType.NODE_BY_NODE_RTLSIM,
            build_cfg.VerificationStepType.STITCHED_IP_RTLSIM,
        ],
        generate_outputs=[
            build_cfg.DataflowOutputType.ESTIMATE_REPORTS,
            build_cfg.DataflowOutputType.STITCHED_IP,
        ],
    )
    assert build.build_dataflow_cfg(str(model_file), cfg) == 0
    output = build_dir / "output"
    final = ModelWrapper(str(output / "intermediate_models" / "step_create_stitched_ip.onnx"))
    sparse = [
        node.name
        for node in final.graph.node
        if node.op_type == "MVAU_rtl" and getCustomOp(node).get_nodeattr("weight_format") == "sfcsr"
    ]
    assert len(sparse) == 1
    results = sorted(path.name for path in (output / "verification_output").iterdir())
    assert len(results) == 4
    assert all(name.endswith("_SUCCESS.npy") for name in results), results

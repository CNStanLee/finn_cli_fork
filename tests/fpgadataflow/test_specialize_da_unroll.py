"""Tests for the build option ``da_mvau_unroll``: ``SpecializeDAMVAU`` unrolls a folded MVAU
into the distributed-arithmetic RTL MVU if its adder graph is estimated to take fewer
resources than the layer as it is."""

import pytest

import numpy as np
import qonnx.core.onnx_exec as oxe
from collections.abc import Iterator
from pathlib import Path
from qonnx.custom_op.registry import getCustomOp

from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.builder.build_dataflow_steps import (
    step_apply_folding_config,
    step_target_fps_parallelization,
)
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.specialize_layers import (
    SpecializeDAMVAU,
    SpecializeSparseMVAU,
    lut_equivalents,
)
from finn.util.basic import make_build_dir, robust_rmtree
from tests.fpgadataflow.test_specialize_sparse_mvau import (
    DENSE_STEPS,
    MH,
    MW,
    PART,
    PE,
    SIMD,
    make_layer,
    sparse_weights,
)


def is_da(node: object) -> bool:
    """Return whether a node is the distributed-arithmetic RTL MVU."""
    return (
        node.op_type == "MVAU_rtl"
        and getCustomOp(node).get_nodeattr("mem_mode") == "internal_embedded"
    )


@pytest.fixture
def build_dir() -> Iterator[Path]:
    """Return a temporary directory that is removed after the test."""
    directory = Path(make_build_dir("test_da_unroll_"))
    yield directory
    robust_rmtree(directory)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("impl", ["hls", "rtl"])
def test_da_unroll_takes_a_layer_with_few_nonzero_weights(impl: str) -> None:
    """The adder graph of a few nonzero weights is smaller than the folded layer with its
    multipliers and its weight memory."""
    weights = sparse_weights(density=0.03)
    model = make_layer(weights, impl)
    folded = getCustomOp(model.graph.node[0])
    folded_resources = folded.node_res_estimation(PART)

    # the folding does not unroll the layer: nothing happens unless asked for
    kept, modified = SpecializeDAMVAU().apply(model)
    assert not modified
    assert kept.graph.node[0] == model.graph.node[0]

    unrolled = model.transform(SpecializeDAMVAU(unroll_fpgapart=PART, clk_ns=5.0))
    node = unrolled.graph.node[0]
    inst = getCustomOp(node)
    assert is_da(node)
    assert node.name == model.graph.node[0].name
    assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (MH, MW)
    assert inst.get_nodeattr("resType") == "lut"
    assert inst.get_nodeattr("weight_format") == "dense"
    # the solver has run: its cost is the estimate
    assert inst.get_nodeattr("da_cost") > 0
    resources = inst.node_res_estimation(PART)
    assert resources["BRAM_18K"] == resources["DSP"] == 0
    assert lut_equivalents(resources) < lut_equivalents(folded_resources)
    # one input vector per cycle instead of the steps of the folded schedule
    assert inst.get_exp_cycles() < folded.get_exp_cycles() == DENSE_STEPS

    unrolled = unrolled.transform(SetExecMode("cppsim"))
    x = np.random.default_rng(2).integers(0, 16, (1, MW)).astype(np.float32)
    assert np.array_equal(oxe.execute_onnx(unrolled, {"inp": x})["outp"], x @ weights)


@pytest.mark.fpgadataflow
def test_da_unroll_keeps_a_layer_whose_adder_graph_is_larger() -> None:
    """Without zeros the adder graph of all weights is larger than the folded layer."""
    model = make_layer(sparse_weights(density=1.0))
    kept, modified = SpecializeDAMVAU(unroll_fpgapart=PART, clk_ns=5.0).apply(model)
    assert not modified
    assert kept.graph.node[0] == model.graph.node[0]


@pytest.mark.fpgadataflow
def test_da_unroll_counts_the_wider_streams() -> None:
    """The unrolled layer takes its whole input vector and gives all its outputs at once.
    These bits count against it, as its neighbours have to be adapted to them."""
    weights = sparse_weights(density=0.03)
    model = make_layer(weights)
    folded = getCustomOp(model.graph.node[0])
    unrolled = getCustomOp(
        model.transform(SpecializeDAMVAU(unroll_fpgapart=PART, clk_ns=5.0)).graph.node[0]
    )
    assert unrolled.get_instream_width(0) == MW * 4 > folded.get_instream_width(0) == SIMD * 4
    assert unrolled.get_outstream_width(0) > folded.get_outstream_width(0)
    margin = lut_equivalents(folded.node_res_estimation(PART)) - lut_equivalents(
        unrolled.node_res_estimation(PART)
    )
    streams = (
        unrolled.get_instream_width(0)
        + unrolled.get_outstream_width(0)
        - folded.get_instream_width(0)
        - folded.get_outstream_width(0)
    )
    # the layer was unrolled since its saving exceeds the bits of the wider streams
    assert margin > streams > 0


@pytest.mark.fpgadataflow
def test_da_unroll_does_not_try_layers_with_many_nonzero_weights() -> None:
    """The solver is only run up to a number of nonzero weights."""
    weights = sparse_weights(density=0.03)
    nonzeros = int(np.count_nonzero(weights))
    model = make_layer(weights)
    for max_nonzeros, expected in [(nonzeros - 1, False), (nonzeros, True)]:
        result = model.transform(
            SpecializeDAMVAU(unroll_fpgapart=PART, clk_ns=5.0, max_nonzeros=max_nonzeros)
        )
        assert is_da(result.graph.node[0]) == expected, max_nonzeros


@pytest.mark.fpgadataflow
def test_da_unroll_keeps_layers_that_do_not_qualify() -> None:
    """The constraints of the DA core apply to the layers that are unrolled as well."""
    weights = sparse_weights(density=0.03)
    for attrs in ({"act": True}, {"mem_mode": "external"}, {"resType": "dsp", "impl": "rtl"}):
        model = make_layer(weights, **attrs)
        kept, modified = SpecializeDAMVAU(unroll_fpgapart=PART, clk_ns=5.0).apply(model)
        assert not modified, attrs
        assert kept.graph.node[0] == model.graph.node[0]


@pytest.mark.fpgadataflow
def test_da_unroll_replaces_a_sparse_layer_that_is_larger() -> None:
    """A layer on the sparse RTL MVU is judged like any other folded layer, and loses its
    weight format when it is unrolled."""
    weights = sparse_weights(density=0.03)
    sparse = make_layer(weights).transform(SpecializeSparseMVAU(regroup=True))
    inst = getCustomOp(sparse.graph.node[0])
    assert inst.get_nodeattr("weight_format") == "sfcsr"
    assert inst.get_nodeattr("sfcsr_regroup") == 1
    unrolled = sparse.transform(SpecializeDAMVAU(unroll_fpgapart=PART, clk_ns=5.0))
    node = unrolled.graph.node[0]
    assert is_da(node)
    assert getCustomOp(node).get_nodeattr("weight_format") == "dense"
    assert getCustomOp(node).get_nodeattr("sfcsr_regroup") == 0
    assert lut_equivalents(getCustomOp(node).node_res_estimation(PART)) < lut_equivalents(
        inst.node_res_estimation(PART)
    )


@pytest.mark.fpgadataflow
def test_da_unroll_still_switches_layers_that_the_folding_unrolls() -> None:
    """A layer that the folding unrolls becomes a DA core whatever its resources."""
    model = make_layer(sparse_weights(density=1.0), pe=MH, simd=MW)
    for transform in (SpecializeDAMVAU(), SpecializeDAMVAU(unroll_fpgapart=PART, clk_ns=5.0)):
        assert is_da(model.transform(transform).graph.node[0])


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "options, unrolled",
    [
        ({}, False),
        ({"enable_da_mvau": True}, False),
        ({"da_mvau_unroll": True}, False),
        ({"enable_da_mvau": True, "da_mvau_unroll": True}, True),
    ],
)
def test_step_target_fps_parallelization_unrolls_layers(
    options: dict, unrolled: bool, build_dir: Path
) -> None:
    """For a folding derived from target_fps, da_mvau_unroll unrolls the layers whose
    adder graphs are smaller, and the later step leaves them alone."""
    weights = sparse_weights(density=0.03)
    cfg = DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=10.0,
        fpga_part=PART,
        generate_outputs=[],
        # 64 cycles of 10 ns per frame
        target_fps=1_562_500,
        **options,
    )
    assert cfg.da_mvau_unroll is options.get("da_mvau_unroll", False)
    model = step_target_fps_parallelization(make_layer(weights, pe=1, simd=1), cfg)
    model = step_apply_folding_config(model, cfg)
    node = model.graph.node[0]
    inst = getCustomOp(node)
    assert is_da(node) == unrolled
    if unrolled:
        assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (MH, MW)
        assert inst.get_nodeattr("cycles_estimate") == inst.get_exp_cycles() < DENSE_STEPS
    else:
        assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (PE, SIMD)
        assert inst.get_exp_cycles() == DENSE_STEPS

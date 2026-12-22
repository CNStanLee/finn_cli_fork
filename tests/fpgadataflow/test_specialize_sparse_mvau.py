"""Tests for the build option ``enable_sparse_mvau``: the ``SpecializeSparseMVAU``
transformation, its place in ``step_target_fps_parallelization`` and
``step_apply_folding_config``, and builds of a pruned network.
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
import finn.transformation.fpgadataflow.specialize_layers as specialize_layers
from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.builder.build_dataflow_steps import (
    step_apply_folding_config,
    step_target_fps_parallelization,
)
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
    lut_equivalents,
)
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.sfcsr import cheapest_sfcsr_folding, sfcsr_group_beats, sfcsr_windows, sfidx_width
from tests.fpgadataflow.test_fpgadataflow_mvau import make_single_fclayer_modelwrapper

PART = "xczu7ev-ffvc1156-2-e"
MW, MH = 64, 32
PE, SIMD = 4, 8
DENSE_STEPS = (MH // PE) * (MW // SIMD)
# with 4 bit weights, the default mvau_wwidth_max of 36 allows up to SIMD=9
MAX_SIMD = 9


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


def cheapest_by_resources(
    weights: np.ndarray,
    max_cycles: int,
    min_speedup: float = 2.0,
    regroup: bool = False,
    **layer: int | str,
) -> tuple[int, int, int] | None:
    """Return (PE, SIMD, beats) of the sparse folding with the lowest estimated resources
    that stays within the cycles, gains enough and does not need more than the dense layer
    with PE and SIMD, by trying every folding."""
    dense = getCustomOp(make_layer(weights, **layer).graph.node[0]).node_res_estimation(PART)
    best = None
    for pe in (d for d in range(1, MH + 1) if MH % d == 0):
        for simd in (d for d in range(1, MAX_SIMD + 1) if MW % d == 0):
            beats = int(sfcsr_group_beats(weights.T, pe, simd).sum())
            if regroup:
                beats = min(beats, int(sfcsr_group_beats(weights.T, pe, simd, True).sum()))
            cycles = max(MW // simd, beats)
            if cycles > max_cycles or (MW * MH) / (pe * simd * cycles) < min_speedup:
                continue
            # the sparse variant at this folding, switched whatever it gains
            sparse = make_layer(weights, **{**layer, "pe": pe, "simd": simd}).transform(
                SpecializeSparseMVAU(min_speedup=0, regroup=regroup)
            )
            resources = getCustomOp(sparse.graph.node[0]).node_res_estimation(PART)
            luts = lut_equivalents(resources)
            if luts > lut_equivalents(dense) or resources["DSP"] > dense["DSP"]:
                continue
            candidate = (luts, pe * simd, cycles, simd, pe, beats)
            if best is None or candidate < best:
                best = candidate
    return None if best is None else (best[4], best[3], best[5])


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


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("impl", ["hls", "rtl"])
@pytest.mark.parametrize("target", [DENSE_STEPS, 2 * DENSE_STEPS, DENSE_STEPS // 2])
def test_specialize_sparse_mvau_folds_for_the_cycles_per_frame(impl: str, target: int) -> None:
    """With cycles per frame to reach, the sparse layer gets the folding with the fewest
    multipliers that stays within them."""
    weights = sparse_weights()
    model = make_layer(weights, impl)
    switched = model.transform(SpecializeSparseMVAU(target_cycles_per_frame=target))
    inst = getCustomOp(switched.graph.node[0])
    pe, simd, beats = cheapest_sfcsr_folding(weights.T, target, max_simd=MAX_SIMD)
    assert switched.graph.node[0].op_type == "MVAU_rtl"
    assert inst.get_nodeattr("weight_format") == "sfcsr"
    assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (pe, simd)
    assert inst.get_nodeattr("sfcsr_beats") == beats
    assert inst.get_nodeattr("sfcsr_folding") == [pe, simd]
    assert inst.get_exp_cycles() == max(MW // simd, beats) <= target
    # fewer multipliers than the dense folding, which takes DENSE_STEPS
    assert pe * simd < PE * SIMD
    assert simd <= MAX_SIMD
    if target >= DENSE_STEPS:
        assert pe * simd <= PE * SIMD // 2

    # the switched node computes the same as the weight matrix
    switched = switched.transform(SetExecMode("cppsim"))
    x = np.random.default_rng(2).integers(0, 16, (1, MW)).astype(np.float32)
    assert np.array_equal(oxe.execute_onnx(switched, {"inp": x})["outp"], x @ weights)


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_cycles_per_frame_cover_all_input_vectors() -> None:
    """The cycles per frame are shared by the input vectors of a frame."""
    weights = sparse_weights()
    single = make_layer(weights).transform(SpecializeSparseMVAU(target_cycles_per_frame=64))
    conv = make_layer(weights, numInputVectors=[1, 3, 3]).transform(
        SpecializeSparseMVAU(target_cycles_per_frame=9 * 64)
    )
    single_inst, conv_inst = getCustomOp(single.graph.node[0]), getCustomOp(conv.graph.node[0])
    for attr in ("PE", "SIMD", "sfcsr_beats"):
        assert conv_inst.get_nodeattr(attr) == single_inst.get_nodeattr(attr), attr
    assert conv_inst.get_exp_cycles() == 9 * single_inst.get_exp_cycles() <= 9 * 64


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_limits_simd_like_set_folding() -> None:
    """mvau_wwidth_max bounds the SIMD of the sparse folding as it bounds the dense one."""
    weights = sparse_weights()
    model = make_layer(weights)
    # 8 cycles need SIMD >= 8: 8 input words
    wide = model.transform(SpecializeSparseMVAU(target_cycles_per_frame=8, mvau_wwidth_max=36))
    assert getCustomOp(wide.graph.node[0]).get_nodeattr("SIMD") == 8
    assert getCustomOp(wide.graph.node[0]).get_exp_cycles() == 8
    # 4 bit weights with at most 16 bits per multiplier row: SIMD <= 4, so that no folding
    # reaches 8 cycles and the layer keeps its folding
    narrow = model.transform(SpecializeSparseMVAU(target_cycles_per_frame=8, mvau_wwidth_max=16))
    inst = getCustomOp(narrow.graph.node[0])
    assert narrow.graph.node[0].op_type == "MVAU_rtl"
    assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (PE, SIMD)
    assert inst.get_exp_cycles() == max(
        MW // SIMD, int(sfcsr_group_beats(weights.T, PE, SIMD).sum())
    )


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_keeps_dense_layers_when_folding_anew() -> None:
    """A layer without zeros needs all its multipliers, whatever the folding."""
    model = make_layer(sparse_weights(density=1.0))
    kept, modified = SpecializeSparseMVAU(target_cycles_per_frame=DENSE_STEPS).apply(model)
    assert not modified
    assert kept.graph.node[0] == model.graph.node[0]


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_gain_counts_multipliers_and_cycles() -> None:
    """The gain is the multiplier time of the dense layer over that of the sparse one."""
    weights = sparse_weights()
    model = make_layer(weights)
    pe, simd, beats = cheapest_sfcsr_folding(weights.T, DENSE_STEPS, max_simd=MAX_SIMD)
    gain = (PE * SIMD * DENSE_STEPS) / (pe * simd * max(MW // simd, beats))
    assert gain > sfcsr_speedup(weights) > 2.0
    for min_speedup, expected in [(gain, "MVAU_rtl"), (gain + 0.01, "MVAU_hls")]:
        result = model.transform(
            SpecializeSparseMVAU(min_speedup, target_cycles_per_frame=DENSE_STEPS)
        )
        assert result.graph.node[0].op_type == expected, min_speedup


@pytest.mark.fpgadataflow
def test_lut_equivalents_count_memories_as_distributed_ram() -> None:
    """A LUT holds 64 bits as distributed RAM, a RAMB18 18 kbit and a URAM 288 kbit."""
    assert lut_equivalents({"LUT": 10, "BRAM_18K": 0, "URAM": 0, "DSP": 3}) == 10
    assert lut_equivalents({"LUT": 10, "BRAM_18K": 2, "URAM": 1, "DSP": 0}) == 10 + 2 * 288 + 4608
    assert lut_equivalents({}) == 0


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("impl", ["hls", "rtl"])
@pytest.mark.parametrize("target", [DENSE_STEPS, 2 * DENSE_STEPS, DENSE_STEPS // 2])
@pytest.mark.parametrize("density", [0.1, 0.3])
def test_specialize_sparse_mvau_folds_for_the_lowest_estimated_resources(
    impl: str, target: int, density: float
) -> None:
    """With a part to estimate resources for, the sparse layer gets the folding with the
    lowest estimate among those that stay within the cycles and gain enough."""
    weights = sparse_weights(density)
    model = make_layer(weights, impl)
    dense = getCustomOp(model.graph.node[0]).node_res_estimation(PART)
    switched = model.transform(SpecializeSparseMVAU(target_cycles_per_frame=target, fpgapart=PART))
    inst = getCustomOp(switched.graph.node[0])
    expected = cheapest_by_resources(weights, target, impl=impl)
    if expected is None:
        assert switched.graph.node[0] == model.graph.node[0]
        return
    pe, simd, beats = expected
    assert inst.get_nodeattr("weight_format") == "sfcsr"
    assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (pe, simd)
    assert inst.get_nodeattr("sfcsr_beats") == beats
    assert inst.get_nodeattr("sfcsr_folding") == [pe, simd]
    assert inst.get_exp_cycles() == max(MW // simd, beats) <= target
    resources = inst.node_res_estimation(PART)
    assert lut_equivalents(resources) <= lut_equivalents(dense)
    assert resources["DSP"] <= dense["DSP"]
    # not more than the folding with the fewest multipliers takes
    fewest = model.transform(SpecializeSparseMVAU(target_cycles_per_frame=target))
    assert lut_equivalents(resources) <= lut_equivalents(
        getCustomOp(fewest.graph.node[0]).node_res_estimation(PART)
    )


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_folding_by_resources_differs_from_fewest_multipliers() -> None:
    """The folding with the fewest multipliers is not the one with the lowest resources:
    it has more input words, which take wider indices and deeper activation memories."""
    weights = sparse_weights()
    model = make_layer(weights)
    fewest = getCustomOp(
        model.transform(SpecializeSparseMVAU(target_cycles_per_frame=DENSE_STEPS)).graph.node[0]
    )
    cheapest = getCustomOp(
        model.transform(
            SpecializeSparseMVAU(target_cycles_per_frame=DENSE_STEPS, fpgapart=PART)
        ).graph.node[0]
    )
    assert cheapest.get_nodeattr("SIMD") > fewest.get_nodeattr("SIMD")
    assert lut_equivalents(cheapest.node_res_estimation(PART)) < lut_equivalents(
        fewest.node_res_estimation(PART)
    )


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_keeps_layer_that_would_need_more_resources() -> None:
    """Weights of two bits are stored with an index of several bits each: at a moderate
    sparsity the weight memory of the sparse variant outgrows what the multipliers save, if
    it has to be block RAM."""
    rng = np.random.default_rng(0)
    weights = (rng.choice([-1, 1], size=(MW, MH)) * (rng.random((MW, MH)) < 0.3)).astype(np.float32)
    model = make_layer(weights, wdt="INT2", ram_style="block")
    dense = getCustomOp(model.graph.node[0]).node_res_estimation(PART)
    # by the multipliers alone the layer is switched ...
    fewest = model.transform(SpecializeSparseMVAU(target_cycles_per_frame=DENSE_STEPS))
    inst = getCustomOp(fewest.graph.node[0])
    assert fewest.graph.node[0].op_type == "MVAU_rtl"
    assert inst.get_nodeattr("PE") * inst.get_nodeattr("SIMD") <= PE * SIMD // 2
    assert lut_equivalents(inst.node_res_estimation(PART)) > lut_equivalents(dense)
    # ... which the estimated resources prevent
    kept, modified = SpecializeSparseMVAU(target_cycles_per_frame=DENSE_STEPS, fpgapart=PART).apply(
        model
    )
    assert not modified
    assert kept.graph.node[0] == model.graph.node[0]
    assert cheapest_by_resources(weights, DENSE_STEPS, wdt="INT2", ram_style="block") is None


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_does_not_take_more_dsps() -> None:
    """A sparse variant with its multipliers in DSPs has one per slot, the dense RTL MVAU
    packs several multiplications into one."""
    weights = sparse_weights()
    model = make_layer(weights, "rtl", resType="dsp")
    dense = getCustomOp(model.graph.node[0]).node_res_estimation(PART)
    target = DENSE_STEPS // 2
    fewest = model.transform(SpecializeSparseMVAU(target_cycles_per_frame=target))
    assert getCustomOp(fewest.graph.node[0]).node_res_estimation(PART)["DSP"] > dense["DSP"]
    result = model.transform(SpecializeSparseMVAU(target_cycles_per_frame=target, fpgapart=PART))
    assert getCustomOp(result.graph.node[0]).node_res_estimation(PART)["DSP"] <= dense["DSP"]


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_estimates_do_not_apply_to_a_fixed_folding() -> None:
    """At a fixed folding a layer is switched for its speed, whatever its resources."""
    weights = sparse_weights()
    model = make_layer(weights)
    for fpgapart in (None, PART):
        switched = model.transform(SpecializeSparseMVAU(fpgapart=fpgapart))
        inst = getCustomOp(switched.graph.node[0])
        assert inst.get_nodeattr("weight_format") == "sfcsr"
        assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (PE, SIMD)


def uneven_weights(seed: int = 0) -> np.ndarray:
    """Return random INT4 weights of shape (MW, MH) whose outputs differ a lot in their
    numbers of nonzero weights."""
    rng = np.random.default_rng(seed)
    keep = rng.random((MW, MH)) < np.where(np.arange(MH) % 3 == 0, 0.5, 0.04)
    return sparse_weights(density=1.0, seed=seed) * keep


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("impl", ["hls", "rtl"])
def test_specialize_sparse_mvau_regroups_rows_where_that_takes_fewer_beats(impl: str) -> None:
    """With regroup the rows of a layer are regrouped if that takes fewer beats, which
    makes the layer faster at its folding."""
    weights = uneven_weights()
    plain_beats = int(sfcsr_group_beats(weights.T, PE, SIMD).sum())
    beats = int(sfcsr_group_beats(weights.T, PE, SIMD, regroup=True).sum())
    assert beats < plain_beats
    model = make_layer(weights, impl)
    plain = getCustomOp(model.transform(SpecializeSparseMVAU(min_speedup=0)).graph.node[0])
    assert plain.get_nodeattr("sfcsr_regroup") == 0
    assert plain.get_nodeattr("sfcsr_beats") == plain_beats
    regrouped = getCustomOp(
        model.transform(SpecializeSparseMVAU(min_speedup=0, regroup=True)).graph.node[0]
    )
    assert regrouped.get_nodeattr("sfcsr_regroup") == 1
    assert regrouped.get_nodeattr("sfcsr_beats") == beats
    assert regrouped.get_nodeattr("sfcsr_folding") == [PE, SIMD, 1]
    assert regrouped.get_exp_cycles() == max(MW // SIMD, beats) < plain.get_exp_cycles()

    # a gain that only regrouping reaches
    gain = DENSE_STEPS / max(MW // SIMD, beats)
    assert gain > DENSE_STEPS / max(MW // SIMD, plain_beats)
    for regroup in (True, False):
        result, modified = SpecializeSparseMVAU(gain, regroup=regroup).apply(model)
        assert modified == regroup
        if regroup:
            assert getCustomOp(result.graph.node[0]).get_nodeattr("weight_format") == "sfcsr"
        else:
            assert result.graph.node[0] == model.graph.node[0]


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_does_not_regroup_rows_for_nothing() -> None:
    """Rows that all need the same beats are left in their row groups, as are those of a
    layer with a single row per row group."""
    even = np.zeros((MW, MH), dtype=np.float32)
    even[::4, :] = 1
    for weights, pe in [(even, PE), (uneven_weights(), 1)]:
        model = make_layer(weights, pe=pe)
        inst = getCustomOp(
            model.transform(SpecializeSparseMVAU(min_speedup=0, regroup=True)).graph.node[0]
        )
        assert inst.get_nodeattr("weight_format") == "sfcsr"
        assert inst.get_nodeattr("sfcsr_regroup") == 0
        assert inst.get_nodeattr("sfcsr_folding") == [pe, SIMD]
        assert inst.get_nodeattr("sfcsr_beats") == sfcsr_group_beats(weights.T, pe, SIMD).sum()


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_folds_regrouped_rows_with_fewer_multipliers() -> None:
    """Folded anew, a layer with regrouped rows reaches the cycles per frame with fewer
    multipliers."""
    weights = uneven_weights()
    model = make_layer(weights)
    nodes = {
        regroup: getCustomOp(
            model.transform(
                SpecializeSparseMVAU(
                    min_speedup=0, target_cycles_per_frame=DENSE_STEPS, regroup=regroup
                )
            ).graph.node[0]
        )
        for regroup in (False, True)
    }
    plain, regrouped = nodes[False], nodes[True]
    assert plain.get_nodeattr("sfcsr_regroup") == 0
    assert regrouped.get_nodeattr("sfcsr_regroup") == 1
    assert max(plain.get_exp_cycles(), regrouped.get_exp_cycles()) <= DENSE_STEPS
    pe, simd = regrouped.get_nodeattr("PE"), regrouped.get_nodeattr("SIMD")
    assert regrouped.get_nodeattr("sfcsr_beats") == int(
        sfcsr_group_beats(weights.T, pe, simd, regroup=True).sum()
    )
    assert pe * simd < plain.get_nodeattr("PE") * plain.get_nodeattr("SIMD")
    assert (pe, simd) == cheapest_sfcsr_folding(
        weights.T, DENSE_STEPS, max_simd=MAX_SIMD, regroup=True
    )[:2]


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_folds_regrouped_rows_with_fewer_resources() -> None:
    """With estimated resources, a layer with regrouped rows gets the folding with the
    lowest estimate, which is lower than that of any folding without regrouping."""
    weights = uneven_weights()
    model = make_layer(weights)
    dense = lut_equivalents(getCustomOp(model.graph.node[0]).node_res_estimation(PART))
    costs = {}
    for regroup in (False, True):
        result = model.transform(
            SpecializeSparseMVAU(
                min_speedup=1.0,
                target_cycles_per_frame=DENSE_STEPS,
                fpgapart=PART,
                regroup=regroup,
            )
        )
        inst = getCustomOp(result.graph.node[0])
        expected = cheapest_by_resources(weights, DENSE_STEPS, min_speedup=1.0, regroup=regroup)
        if expected is None:
            assert result.graph.node[0] == model.graph.node[0]
        else:
            assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == expected[:2]
            assert inst.get_nodeattr("sfcsr_beats") == expected[2]
        costs[regroup] = lut_equivalents(inst.node_res_estimation(PART))
    assert getCustomOp(result.graph.node[0]).get_nodeattr("sfcsr_regroup") == 1
    assert costs[True] < costs[False] <= dense


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_counts_the_beats_of_a_changed_folding_again() -> None:
    """A sparse layer whose folding was changed afterwards gets its beats counted again."""
    weights = sparse_weights()
    model = make_layer(weights).transform(SpecializeSparseMVAU())
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("PE", 2)
    inst.set_nodeattr("SIMD", 4)
    assert inst.get_exp_cycles() == (MH // 2) * (MW // 4)  # the stale count is not used
    model, modified = SpecializeSparseMVAU().apply(model)
    inst = getCustomOp(model.graph.node[0])
    beats = int(sfcsr_group_beats(weights.T, 2, 4).sum())
    assert not modified
    assert inst.get_nodeattr("sfcsr_folding") == [2, 4]
    assert inst.get_nodeattr("sfcsr_beats") == beats
    assert inst.get_exp_cycles() == max(MW // 4, beats)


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
    assert cfg.sparse_mvau_regroup is True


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
        assert inst.get_nodeattr("sfcsr_folding")[:2] == [PE, SIMD]
        assert inst.get_exp_cycles() < DENSE_STEPS
    else:
        assert inst.get_exp_cycles() == DENSE_STEPS


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "target_fps, folding_file, expected",
    [
        # fixed before the build or by the configuration file: switched for its speed
        (None, False, "MVAU_rtl"),
        (None, True, "MVAU_rtl"),
        (1_000_000, True, "MVAU_rtl"),
        # derived from target_fps: step_target_fps_parallelization has made the choice
        (1_000_000, False, "MVAU_hls"),
    ],
)
def test_step_apply_folding_config_leaves_a_folding_from_target_fps_alone(
    target_fps: int | None, folding_file: bool, expected: str, build_dir: Path
) -> None:
    """A layer that step_target_fps_parallelization kept dense for its resources is not
    switched for its speed afterwards."""
    weights = sparse_weights()
    assert sfcsr_speedup(weights) > 2.0
    model = make_layer(weights)
    folding_config_file = None
    if folding_file:
        folding_config_file = build_dir / "folding_config.json"
        folding_config_file.write_text(
            json.dumps({"Defaults": {}, model.graph.node[0].name: {"PE": PE, "SIMD": SIMD}})
        )
    cfg = DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=10.0,
        fpga_part=PART,
        generate_outputs=[],
        target_fps=target_fps,
        folding_config_file=folding_config_file,
        enable_sparse_mvau=True,
    )
    model = step_apply_folding_config(model, cfg)
    inst = getCustomOp(model.graph.node[0])
    assert model.graph.node[0].op_type == expected
    assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (PE, SIMD)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("regroup", [False, True])
def test_steps_regroup_rows_unless_the_option_is_off(regroup: bool, build_dir: Path) -> None:
    """Both steps that choose sparse layers regroup their rows, which sparse_mvau_regroup
    turns off."""
    weights = uneven_weights()
    cfg = DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=10.0,
        fpga_part=PART,
        generate_outputs=[],
        enable_sparse_mvau=True,
        sparse_mvau_min_speedup=1.0,
        sparse_mvau_regroup=regroup,
    )
    # a folding that the model brings along
    fixed = getCustomOp(step_apply_folding_config(make_layer(weights), cfg).graph.node[0])
    assert fixed.get_nodeattr("weight_format") == "sfcsr"
    assert fixed.get_nodeattr("sfcsr_regroup") == int(regroup)
    assert (
        fixed.get_nodeattr("sfcsr_beats")
        == sfcsr_group_beats(weights.T, PE, SIMD, regroup=regroup).sum()
    )
    # a folding derived from target_fps: 64 cycles of 10 ns per frame
    cfg.target_fps = 1_562_500
    folded = step_target_fps_parallelization(make_layer(weights, pe=1, simd=1), cfg)
    inst = getCustomOp(folded.graph.node[0])
    expected = cheapest_by_resources(weights, DENSE_STEPS, min_speedup=1.0, regroup=regroup)
    if expected is None:
        # without regrouping no sparse folding is worth its resources
        assert not regroup
        assert folded.graph.node[0].op_type == "MVAU_hls"
    else:
        assert inst.get_nodeattr("weight_format") == "sfcsr"
        assert inst.get_nodeattr("sfcsr_regroup") == int(regroup)
        assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == expected[:2]
    if regroup:
        assert expected is not None


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("enable", [False, True])
def test_step_target_fps_parallelization_folds_sparse_layers(enable: bool, build_dir: Path) -> None:
    """The folding derived from target_fps gives a sparse layer fewer multipliers for the
    same cycles per frame, and the suggested folding configuration records it."""
    weights = sparse_weights()
    model = make_layer(weights, pe=1, simd=1)
    cfg = DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=10.0,
        fpga_part=PART,
        generate_outputs=[],
        # 64 cycles of 10 ns per frame
        target_fps=1_562_500,
        enable_sparse_mvau=enable,
    )
    assert cfg._resolve_cycles_per_frame() == DENSE_STEPS
    model = step_target_fps_parallelization(model, cfg)
    node = model.graph.node[0]
    inst = getCustomOp(node)
    suggested = json.loads((cfg.get_report_directory() / "auto_folding_config.json").read_text())
    if enable:
        pe, simd, beats = cheapest_by_resources(weights, DENSE_STEPS, regroup=True)
        assert node.op_type == "MVAU_rtl"
        assert node.name == "MVAU_rtl_0"
        assert inst.get_nodeattr("weight_format") == "sfcsr"
        assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (pe, simd)
        assert pe * simd < PE * SIMD
        assert inst.get_exp_cycles() == max(MW // simd, beats) <= DENSE_STEPS
        assert inst.get_nodeattr("cycles_estimate") == inst.get_exp_cycles()
        assert (suggested["MVAU_rtl_0"]["PE"], suggested["MVAU_rtl_0"]["SIMD"]) == (pe, simd)
    else:
        assert node.op_type == "MVAU_hls"
        assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (PE, SIMD)
        assert inst.get_exp_cycles() == DENSE_STEPS
        assert (suggested["MVAU_hls_0"]["PE"], suggested["MVAU_hls_0"]["SIMD"]) == (PE, SIMD)


@pytest.mark.fpgadataflow
def test_step_target_fps_parallelization_never_slows_the_network_down(build_dir: Path) -> None:
    """The dense folding is often faster than the target, as its folding factors have to
    divide the layer sizes. The sparse layers are folded for what it achieved."""
    weights = sparse_weights()
    model = make_layer(weights, pe=1, simd=1)
    cfg = DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=10.0,
        fpga_part=PART,
        generate_outputs=[],
        # 100 cycles per frame: the dense folding takes 64, the next slower one 128
        target_fps=1_000_000,
        enable_sparse_mvau=True,
    )
    assert cfg._resolve_cycles_per_frame() == 100
    model = step_target_fps_parallelization(model, cfg)
    inst = getCustomOp(model.graph.node[0])
    pe, simd, beats = cheapest_by_resources(weights, DENSE_STEPS, regroup=True)
    assert (pe, simd) != cheapest_by_resources(weights, 100, regroup=True)[:2]
    assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (pe, simd)
    assert inst.get_exp_cycles() <= DENSE_STEPS


@pytest.mark.fpgadataflow
def test_step_target_fps_parallelization_folds_for_the_achieved_cycles(build_dir: Path) -> None:
    """If the dense folding misses the target, the sparse layers are folded for the cycles
    it achieved: they do not get faster than the network, but cheaper."""
    weights = sparse_weights()
    model = make_layer(weights, pe=1, simd=1)
    cfg = DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=10.0,
        fpga_part=PART,
        generate_outputs=[],
        # 2 cycles per frame, out of reach with SIMD limited to 8: 8 input words
        target_fps=50_000_000,
        enable_sparse_mvau=True,
    )
    assert cfg._resolve_cycles_per_frame() == 2
    dense = step_target_fps_parallelization(
        model, DataflowBuildConfig(**{**cfg.__dict__, "enable_sparse_mvau": False})
    )
    dense_inst = getCustomOp(dense.graph.node[0])
    achieved = dense_inst.get_exp_cycles()
    assert achieved == MW // SIMD == 8
    assert (dense_inst.get_nodeattr("PE"), dense_inst.get_nodeattr("SIMD")) == (MH, SIMD)

    sparse = step_target_fps_parallelization(model, cfg)
    inst = getCustomOp(sparse.graph.node[0])
    pe, simd, beats = cheapest_by_resources(weights, achieved, regroup=True, pe=MH, simd=SIMD)
    assert sparse.graph.node[0].op_type == "MVAU_rtl"
    assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (pe, simd)
    assert inst.get_exp_cycles() == achieved
    assert pe * simd <= MH * SIMD // 2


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
        # the build option regroups the rows by default
        beats = int(sfcsr_group_beats(weights.T, 4, 8, regroup=True).sum())
        assert beats < int(sfcsr_group_beats(weights.T, 4, 8).sum())
        assert first.get_nodeattr("sfcsr_regroup") == 1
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


@pytest.mark.fpgadataflow
def test_enable_sparse_mvau_target_fps_build(build_dir: Path) -> None:
    """With a folding derived from target_fps, the network keeps its throughput and the
    layer with sparse weights gets by with fewer multipliers."""
    model_file, _, _ = export_pruned_mlp(build_dir)
    slots, cycles, formats = {}, {}, {}
    for enable in (False, True):
        output = build_dir / f"output_{enable}"
        cfg = DataflowBuildConfig(
            output_dir=str(output),
            synth_clk_period_ns=5.0,
            fpga_part=PART,
            standalone_thresholds=True,
            target_fps=2_000_000,
            steps=build_cfg.estimate_only_dataflow_steps,
            generate_outputs=[build_cfg.DataflowOutputType.ESTIMATE_REPORTS],
            save_intermediate_models=True,
            enable_sparse_mvau=enable,
        )
        assert build.build_dataflow_cfg(str(model_file), cfg) == 0
        final = ModelWrapper(
            str(output / "intermediate_models" / "step_generate_estimate_reports.onnx")
        )
        performance = json.loads(
            (output / "report" / "estimate_network_performance.json").read_text()
        )
        mvaus = [getCustomOp(node) for node in final.graph.node if node.op_type == "MVAU_rtl"]
        assert len(mvaus) == 3
        slots[enable] = [inst.get_nodeattr("PE") * inst.get_nodeattr("SIMD") for inst in mvaus]
        formats[enable] = [inst.get_nodeattr("weight_format") for inst in mvaus]
        cycles[enable] = performance["max_cycles"]
    # 100 cycles of 5 ns per frame, and never slower than with the dense folding
    assert cycles[False] <= 100
    assert cycles[True] <= cycles[False]
    assert formats[False] == ["dense", "dense", "dense"]
    # about 90 % of the weights of the first layer are zero: at least half the multipliers
    assert formats[True][0] == "sfcsr"
    assert slots[True][0] <= slots[False][0] // 2
    # a layer that stays dense keeps its folding
    for layer in (1, 2):
        if formats[True][layer] == "dense":
            assert slots[True][layer] == slots[False][layer]
        else:
            assert slots[True][layer] < slots[False][layer]


# Short indices: weights with N:M sparsity along the lanes are indexed within windows


def lane_weights(n: int = 1, m: int = 4, stride: int = 8, seed: int = 0) -> np.ndarray:
    """Return INT4 weights of shape (MW, MH) that keep N of every M of the inputs
    ``l, l + stride, l + 2 * stride, ...`` of every output."""
    rng = np.random.default_rng(seed)
    values = rng.integers(1, 8, size=(MH, MW)) * rng.choice([-1, 1], size=(MH, MW))
    score = rng.random((MH, MW // stride // m, m, stride))
    keep = score.argsort(axis=2).argsort(axis=2) < n
    return (values * keep.reshape(MH, MW)).T.astype(np.float32)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("short_index", [False, True])
def test_specialize_sparse_mvau_short_index_at_a_fixed_folding(short_index: bool) -> None:
    """A layer with N:M sparsity along the lanes is switched with short indices if they
    are allowed, which takes the same beats and a shorter weight memory word."""
    weights = lane_weights()
    switched = make_layer(weights).transform(SpecializeSparseMVAU(1.0, short_index=short_index))
    inst = getCustomOp(switched.graph.node[0])
    assert inst.get_nodeattr("weight_format") == "sfcsr"
    assert inst.get_nodeattr("sfcsr_short_index") == int(short_index)
    assert inst.get_nodeattr("sfcsr_beats") == (MH // PE) * (MW // SIMD) // 4
    # 8 input words: windows of 4 at the stride of the folding
    assert inst.get_nodeattr("sfcsr_window") == (4 if short_index else 0)
    index_bits = sfidx_width(4 if short_index else MW // SIMD)
    assert inst.get_instream_width(1) == PE * SIMD * (4 + index_bits) + 1


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_short_index_leaves_uneven_weights_alone() -> None:
    """Weights without the pattern are switched as before."""
    weights = sparse_weights()
    plain = getCustomOp(make_layer(weights).transform(SpecializeSparseMVAU(1.0)).graph.node[0])
    short = getCustomOp(
        make_layer(weights).transform(SpecializeSparseMVAU(1.0, short_index=True)).graph.node[0]
    )
    assert short.get_nodeattr("sfcsr_short_index") == 1
    assert short.get_nodeattr("sfcsr_window") == 0
    assert short.get_nodeattr("sfcsr_beats") == plain.get_nodeattr("sfcsr_beats")
    assert short.get_instream_width(1) == plain.get_instream_width(1)


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_folds_with_short_indices_for_fewer_resources() -> None:
    """When folding for the lowest estimated resources, short indices count: the layer
    never takes more weight memory than with full indices, and its folding keeps the
    weights even."""
    weights = lane_weights()
    kwargs = dict(
        target_cycles_per_frame=DENSE_STEPS, mvau_wwidth_max=36, fpgapart=PART, regroup=True
    )
    plain = getCustomOp(
        make_layer(weights).transform(SpecializeSparseMVAU(1.0, **kwargs)).graph.node[0]
    )
    short = getCustomOp(
        make_layer(weights)
        .transform(SpecializeSparseMVAU(1.0, short_index=True, **kwargs))
        .graph.node[0]
    )
    assert plain.get_nodeattr("weight_format") == short.get_nodeattr("weight_format") == "sfcsr"
    simd = short.get_nodeattr("SIMD")
    assert 8 % simd == 0
    assert short.get_nodeattr("sfcsr_window") == 4 * 8 // simd
    assert short.get_exp_cycles() <= DENSE_STEPS

    def memory_bits(inst: object) -> int:
        return inst.memstream_depth() * inst.get_instream_width(1)

    assert memory_bits(short) < memory_bits(plain)
    assert lut_equivalents(short.node_res_estimation(PART)) <= lut_equivalents(
        plain.node_res_estimation(PART)
    )


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("short_index", [False, True])
def test_steps_use_short_indices_unless_the_option_is_off(
    short_index: bool, build_dir: Path
) -> None:
    """Both steps that choose sparse layers give them short indices, which
    sparse_mvau_short_index turns off."""
    weights = lane_weights()
    cfg = DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=10.0,
        fpga_part=PART,
        generate_outputs=[],
        enable_sparse_mvau=True,
        sparse_mvau_min_speedup=1.0,
        sparse_mvau_short_index=short_index,
    )
    assert DataflowBuildConfig(
        output_dir="", synth_clk_period_ns=10.0, generate_outputs=[]
    ).sparse_mvau_short_index
    fixed = getCustomOp(step_apply_folding_config(make_layer(weights), cfg).graph.node[0])
    assert fixed.get_nodeattr("weight_format") == "sfcsr"
    assert fixed.get_nodeattr("sfcsr_window") == (4 if short_index else 0)
    cfg.target_fps = 1_562_500
    folded = step_target_fps_parallelization(make_layer(weights, pe=1, simd=1), cfg)
    inst = getCustomOp(folded.graph.node[0])
    assert inst.get_nodeattr("weight_format") == "sfcsr"
    # 2: the window that the folding was chosen with
    assert inst.get_nodeattr("sfcsr_short_index") == (2 if short_index else 0)
    assert (inst.get_nodeattr("sfcsr_window") > 0) == short_index


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_folds_underfull_windows_with_short_indices() -> None:
    """Weights that have lost some of their N:M weights, as quantization leaves them, are
    still folded with short indices if that takes less weight memory within the cycles."""
    weights = lane_weights(stride=2)
    kept = np.ascontiguousarray(weights.T).reshape(MH, MW // 2 // 4, 4, 2)
    for row in range(MH):  # every output has lost the weights of one of its 8 groups per lane
        for lane in range(2):
            kept[row, (row + lane) % 8, :, lane] = 0
    weights = np.ascontiguousarray(kept.reshape(MH, MW).T)
    kwargs = dict(
        target_cycles_per_frame=DENSE_STEPS, mvau_wwidth_max=36, fpgapart=PART, regroup=True
    )
    plain = getCustomOp(
        make_layer(weights).transform(SpecializeSparseMVAU(1.0, **kwargs)).graph.node[0]
    )
    short = getCustomOp(
        make_layer(weights)
        .transform(SpecializeSparseMVAU(1.0, short_index=True, **kwargs))
        .graph.node[0]
    )
    assert plain.get_nodeattr("weight_format") == short.get_nodeattr("weight_format") == "sfcsr"
    assert short.get_nodeattr("sfcsr_max_beats") == DENSE_STEPS
    assert short.get_nodeattr("sfcsr_window") > 0
    assert short.get_exp_cycles() <= DENSE_STEPS
    assert lut_equivalents(short.node_res_estimation(PART)) <= lut_equivalents(
        plain.node_res_estimation(PART)
    )


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_prices_a_folding_as_it_builds_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The price of every folding is the estimate of the layer with that folding. Regrouping
    the rows takes fewer beats of long indices for some foldings of these weights, but not of
    short ones, so that the layer is built without it and must not be charged for it."""
    kept = np.ascontiguousarray(lane_weights().T).reshape(MH, MW // 8 // 4, 4, 8)
    # some groups have lost their weight, as quantization leaves them
    kept = kept * (np.random.default_rng(0).random((MH, MW // 8 // 4, 1, 8)) < 0.7)
    weights = np.ascontiguousarray(kept.reshape(MH, MW).T).astype(np.float32)
    prices: dict[tuple[int, int], float] = {}

    def record(matrix: np.ndarray, max_cycles: int, **kwargs: object) -> tuple | None:
        cost = kwargs.pop("cost")

        def recorded(pe: int, simd: int, beats: int) -> float:
            prices[pe, simd] = cost(pe, simd, beats)
            return prices[pe, simd]

        return cheapest_sfcsr_folding(matrix, max_cycles, cost=recorded, **kwargs)

    monkeypatch.setattr(specialize_layers, "cheapest_sfcsr_folding", record)
    transform = SpecializeSparseMVAU(
        1.0,
        target_cycles_per_frame=DENSE_STEPS,
        fpgapart=PART,
        regroup=True,
        short_index=True,
    )
    model = make_layer(weights).transform(transform)
    inst = getCustomOp(model.graph.node[0])
    assert inst.get_nodeattr("weight_format") == "sfcsr"
    chosen = inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")
    assert prices[chosen] == lut_equivalents(inst.node_res_estimation(PART))
    short_without_regrouping = 0
    for (pe, simd), price in prices.items():
        built = []
        for window in (0, *sfcsr_windows(weights.T, pe, simd, DENSE_STEPS)):
            transform._set_folding(inst, model, pe, simd, window=window)
            if window:
                assert not inst.get_nodeattr("sfcsr_regroup")
            built.append(lut_equivalents(inst.node_res_estimation(PART)))
        if np.isfinite(price):
            assert price == min(built), (pe, simd)
        transform._set_folding(inst, model, pe, simd)
        fewer = sfcsr_group_beats(weights.T, pe, simd, True).sum()
        if fewer < sfcsr_group_beats(weights.T, pe, simd).sum() and np.isfinite(price):
            short_without_regrouping += not inst.get_nodeattr("sfcsr_regroup")
    assert short_without_regrouping


def thinned_lane_weights(seed: int = 0) -> np.ndarray:
    """Return random ternary weights of shape (160, 32) with 1:4 sparsity along the lanes at a
    stride of 5, half of whose groups have lost their weight."""
    rng = np.random.default_rng(seed)
    stride, group, inputs, outputs = 5, 4, 160, 32
    weights = np.zeros((inputs, outputs), dtype=np.float32)
    for output in range(outputs):
        for lane in range(stride):
            for first in range(lane, inputs, stride * group):
                if rng.random() < 0.5:
                    weights[first + stride * rng.integers(group), output] = rng.choice([-1, 1])
    return weights


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_estimate_never_rises_with_the_cycles() -> None:
    """A folding is judged with every window, so that a layer never costs more if it may take
    more cycles. The window with the fewest bits of weight memory may be a short one, whose
    narrow and deep memory costs more than the shallow one of a longer window: with 256 cycles
    it would have cost this layer more than with 192."""
    model = make_layer(thinned_lane_weights(), pe=8, simd=40, idt="UINT2", wdt="INT2")
    dense = lut_equivalents(getCustomOp(model.graph.node[0]).node_res_estimation(PART))
    estimates, windows = [], set()
    for cycles in (32, 48, 64, 96, 128, 192, 256):
        node = model.transform(
            SpecializeSparseMVAU(
                target_cycles_per_frame=cycles,
                mvau_wwidth_max=80,
                fpgapart=PART,
                regroup=True,
                short_index=True,
                reorder=True,
                lutram_depth=64,
            )
        ).graph.node[0]
        inst = getCustomOp(node)
        assert inst.get_nodeattr("weight_format") == "sfcsr"
        assert inst.get_exp_cycles() <= cycles
        assert inst.get_nodeattr("sfcsr_short_index") == 2
        windows.add(inst.get_nodeattr("sfcsr_window"))
        estimates.append(lut_equivalents(inst.node_res_estimation(PART)))
    assert len(windows) > 1
    assert estimates == sorted(estimates, reverse=True)
    assert estimates[0] < dense


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("reorder", [False, True])
def test_specialize_sparse_mvau_reorders_the_inputs_at_a_fixed_folding(reorder: bool) -> None:
    """1:4 weights of stride 2 at SIMD 8 get their inputs reordered if that is allowed, which
    keeps every slot full: a quarter of the dense steps, in windows of 4 input words."""
    weights = lane_weights(stride=2)
    switched = make_layer(weights).transform(
        SpecializeSparseMVAU(1.0, short_index=True, reorder=reorder)
    )
    inst = getCustomOp(switched.graph.node[0])
    assert inst.get_nodeattr("weight_format") == "sfcsr"
    assert inst.get_nodeattr("sfcsr_reorder") == ([2, 4] if reorder else [])
    full = (MH // PE) * (MW // SIMD) // 4
    if reorder:
        assert inst.get_nodeattr("sfcsr_beats") == full
        assert inst.get_nodeattr("sfcsr_window") == 4
    else:
        assert inst.get_nodeattr("sfcsr_beats") > full


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_folds_reordered_inputs_by_their_resources() -> None:
    """For a throughput that takes SIMD 8, 1:4 weights of stride 2 need fewer slots once the
    inputs are reordered than any folding of their inputs in their order, and the layer gets
    the reordered folding, within the estimate of the dense layer. In their order the inputs
    leave the layer dense or cost more."""
    weights = lane_weights(stride=2)
    max_cycles = MW // 8
    kwargs = dict(target_cycles_per_frame=max_cycles, fpgapart=PART, regroup=True, short_index=True)
    dense = getCustomOp(make_layer(weights, pe=MH, simd=8).graph.node[0])
    model = make_layer(weights, pe=MH, simd=8).transform(
        SpecializeSparseMVAU(1.0, reorder=True, **kwargs)
    )
    reordered = getCustomOp(model.graph.node[0])
    assert reordered.get_nodeattr("weight_format") == "sfcsr"
    assert reordered.get_nodeattr("sfcsr_reorder") == [2, 4]
    assert reordered.get_nodeattr("SIMD") == 8
    assert reordered.get_nodeattr("sfcsr_folding")[-3:] == [3, 2, 4]
    assert reordered.get_exp_cycles() <= max_cycles
    luts = lut_equivalents(reordered.node_res_estimation(PART))
    assert luts <= lut_equivalents(dense.node_res_estimation(PART))
    plain = cheapest_sfcsr_folding(weights.T, max_cycles, max_simd=MAX_SIMD, regroup=True)
    assert plain is not None and reordered.get_nodeattr("PE") * 8 < plain[0] * plain[1]
    kept = make_layer(weights, pe=MH, simd=8).transform(
        SpecializeSparseMVAU(1.0, reorder=False, **kwargs)
    )
    inst = getCustomOp(kept.graph.node[0])
    if kept.graph.node[0].op_type == "MVAU_rtl" and inst.get_nodeattr("weight_format") == "sfcsr":
        assert lut_equivalents(inst.node_res_estimation(PART)) > luts


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_does_not_reorder_weights_without_a_pattern() -> None:
    """Unstructured sparse weights hold no lane pattern of at most half the weights of a group,
    and their inputs keep their order; 1:4 weights of stride 2 are offered the reordering at
    every SIMD that is a multiple of 2 and splits the inputs into windows of 4 input words."""
    transform = SpecializeSparseMVAU(
        1.0, target_cycles_per_frame=DENSE_STEPS, fpgapart=PART, reorder=True
    )
    weights = sparse_weights(0.4)
    reorders = transform._reorders(weights.T, MAX_SIMD)
    assert all(reorders(simd) == [] for simd in range(1, MAX_SIMD + 1))
    node = make_layer(weights).transform(transform).graph.node[0]
    if node.op_type == "MVAU_rtl":
        assert getCustomOp(node).get_nodeattr("sfcsr_reorder") == []
    reorders = transform._reorders(lane_weights(stride=2).T, MAX_SIMD)
    assert {simd: reorders(simd) for simd in range(1, MAX_SIMD + 1) if reorders(simd)} == {
        4: [[2, 4]],
        8: [[2, 4]],
    }
    assert (
        SpecializeSparseMVAU(reorder=False)._reorders(lane_weights(stride=2).T, MAX_SIMD)(8) == []
    )


def wide_lane_weights(seed: int = 0) -> np.ndarray:
    """Return random INT4 weights of shape (288, 64) with 1:4 sparsity along the lanes at a
    stride of 9: 4608 nonzero weights, which take 72 slots for 64 beats."""
    rng = np.random.default_rng(seed)
    stride, group, inputs, outputs = 9, 4, 288, 64
    weights = np.zeros((inputs, outputs), dtype=np.float32)
    for output in range(outputs):
        for lane in range(stride):
            for first in range(lane, inputs, stride * group):
                kept = first + stride * rng.integers(group)
                weights[kept, output] = rng.integers(1, 8) * rng.choice([-1, 1])
    return weights


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("ram_style", ["auto", "block", "distributed", "ultra"])
def test_specialize_sparse_mvau_holds_shallow_weights_in_distributed_ram(ram_style: str) -> None:
    """Up to lutram_depth words the weights of a sparse layer are held in distributed RAM,
    unless the layer asks for a certain memory."""
    weights = sparse_weights()
    model = make_layer(weights, ram_style=ram_style)
    beats = int(sfcsr_group_beats(weights.T, PE, SIMD).sum())
    shallow = "distributed" if ram_style == "auto" else ram_style
    for lutram_depth, expected in ((0, ram_style), (beats - 1, ram_style), (beats, shallow)):
        switched = model.transform(SpecializeSparseMVAU(lutram_depth=lutram_depth))
        inst = getCustomOp(switched.graph.node[0])
        assert inst.get_nodeattr("weight_format") == "sfcsr"
        assert inst.memstream_depth() == beats
        assert inst.get_nodeattr("ram_style") == expected


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(("idt", "words"), [("UINT4", 64), ("UINT3", 32)])
def test_specialize_sparse_mvau_folds_for_shallow_weights_in_distributed_ram(
    idt: str, words: int
) -> None:
    """A wide weight memory of 64 words is block RAM if synthesis chooses, at an eighth of its
    capacity. With 4-bit activations the layer pays for it, with cheaper multipliers it takes
    twice the slots instead, whose 32 words are distributed RAM. If distributed RAM is
    requested the layer gets the fewest slots for its cycles and the lower estimate."""
    model = make_layer(wide_lane_weights(), pe=8, simd=36, idt=idt)
    cycles = 64
    layers = []
    for lutram_depth in (0, cycles):
        switched = model.transform(
            SpecializeSparseMVAU(
                target_cycles_per_frame=cycles,
                fpgapart=PART,
                short_index=True,
                lutram_depth=lutram_depth,
            )
        )
        layers.append(getCustomOp(switched.graph.node[0]))
    by_synthesis, shallow = layers
    assert by_synthesis.get_nodeattr("ram_style") == "auto"
    assert by_synthesis.memstream_depth() == words
    assert (by_synthesis.node_res_estimation(PART)["BRAM_18K"] > 0) == (words == cycles)
    assert shallow.get_nodeattr("ram_style") == "distributed"
    assert shallow.memstream_depth() == cycles
    assert shallow.node_res_estimation(PART)["BRAM_18K"] == 0
    assert shallow.get_nodeattr("PE") * shallow.get_nodeattr("SIMD") == 4608 // cycles
    assert lut_equivalents(shallow.node_res_estimation(PART)) < lut_equivalents(
        by_synthesis.node_res_estimation(PART)
    )


@pytest.mark.fpgadataflow
def test_specialize_sparse_mvau_chooses_the_memory_for_every_folding() -> None:
    """The memory follows the folding a layer gets, not the ones tried before: the folding of
    the dense layer has shallow weights, the sparse one for more cycles has not."""
    model = make_layer(wide_lane_weights(), pe=8, simd=36)
    fixed = getCustomOp(model.transform(SpecializeSparseMVAU(1.0, lutram_depth=64)).graph.node[0])
    assert fixed.get_nodeattr("weight_format") == "sfcsr"
    assert fixed.memstream_depth() <= 64
    assert fixed.get_nodeattr("ram_style") == "distributed"
    folded = getCustomOp(
        model.transform(
            SpecializeSparseMVAU(
                target_cycles_per_frame=1024, fpgapart=PART, short_index=True, lutram_depth=64
            )
        ).graph.node[0]
    )
    assert folded.get_nodeattr("weight_format") == "sfcsr"
    assert folded.memstream_depth() > 64
    assert folded.get_nodeattr("ram_style") == "auto"


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("lutram_depth", [0, 64])
def test_steps_hold_shallow_weights_in_distributed_ram_unless_the_option_is_off(
    lutram_depth: int, build_dir: Path
) -> None:
    """Both steps that choose sparse layers pass sparse_mvau_lutram_depth on, 64 by default."""
    weights = sparse_weights()
    cfg = DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=10.0,
        fpga_part=PART,
        generate_outputs=[],
        enable_sparse_mvau=True,
        sparse_mvau_lutram_depth=lutram_depth,
    )
    default = DataflowBuildConfig(output_dir="x", synth_clk_period_ns=5.0, generate_outputs=[])
    assert default.sparse_mvau_lutram_depth == 64
    expected = "distributed" if lutram_depth else "auto"
    # a folding that the model brings along
    fixed = getCustomOp(step_apply_folding_config(make_layer(weights), cfg).graph.node[0])
    assert fixed.get_nodeattr("weight_format") == "sfcsr"
    assert fixed.get_nodeattr("ram_style") == expected
    # a folding derived from target_fps: 64 cycles of 10 ns per frame
    cfg.target_fps = 1_562_500
    folded = step_target_fps_parallelization(make_layer(weights, pe=1, simd=1), cfg)
    inst = getCustomOp(folded.graph.node[0])
    assert inst.get_nodeattr("weight_format") == "sfcsr"
    assert inst.memstream_depth() <= 64
    assert inst.get_nodeattr("ram_style") == expected
    suggested = json.loads((cfg.get_report_directory() / "auto_folding_config.json").read_text())
    assert suggested["MVAU_rtl_0"]["ram_style"] == expected

# Copyright (c) 2026, Paderborn University
# SPDX-License-Identifier: BSD-3-Clause

"""Tests of the MVAU microbenchmark configuration validation (pure python)."""

import pytest

from finn.benchmarking.dut.mvau import bench_mvau

pytestmark = pytest.mark.qor


def _params(**overrides: object) -> dict:
    """Fully unrolled 64x64 HLS MVAU as in microbenchmark_da_baseline (pipeline 165233 run 39)."""
    params = {
        "dut": "mvau",
        "idt": "UINT4",
        "wdt": "BIPOLAR",
        "act": None,
        "sparsity_type": "none",
        "sparsity_amount": 0,
        "nhw": [1, 8, 8],
        "mw": 64,
        "mh": 64,
        "sf": 1,
        "nf": 1,
        "m": 1,
        "mem_mode": "internal_decoupled",
        "ram_style": "distributed",
        "ram_style_thr": "distributed",
        "backend": "hls",
        "dut_duplication": 1,
        "instrumentation_no_dma": True,
        "generate_outputs": ["estimate_reports", "stitched_ip", "out_of_context_synth"],
    }
    params.update(overrides)
    return params


def test_bipolar_weights_count_two_bits_outside_xnor_mode():
    # minimize_weight_bit_width turns +-1 weights into INT2: 64 x 64 x 2 = 8192 bits
    assert "weight stream too wide" in bench_mvau.validate(_params())
    # embedded weights are not streamed
    assert bench_mvau.validate(_params(mem_mode="internal_embedded")) is None
    # half the tile fits
    assert bench_mvau.validate(_params(mh=32)) is None


def test_bipolar_weights_count_one_bit_in_xnor_mode():
    # XNOR mode exports the weights as BINARY: 64 x 64 x 1 = 4096 bits
    assert bench_mvau.validate(_params(idt="BIPOLAR")) is None


def _sparse(**overrides: object) -> dict:
    """Folded 64x64 sparse RTL MVAU as in microbenchmark_sparse."""
    params = _params(
        wdt="INT4",
        sparsity_type="unstructured",
        sparsity_amount=0.9,
        sf=8,
        nf=16,
        ram_style="block",
        ram_style_thr="auto",
        backend="rtl",
        weight_format="sfcsr",
    )
    params.update(overrides)
    return params


def test_sparse_core_rules():
    assert bench_mvau.validate(_sparse()) is None
    for res_type in ("lut", "dsp", "auto"):
        assert bench_mvau.validate(_sparse(res_type=res_type)) is None
    assert "res_type must be lut, dsp or auto" in bench_mvau.validate(_sparse(res_type="bram"))
    # the format is a variant of the RTL MVAU with streamed weights
    assert "requires the rtl backend" in bench_mvau.validate(_sparse(backend="hls"))
    assert "requires the rtl backend" in bench_mvau.validate(
        _sparse(mem_mode="internal_embedded", sf=1, nf=1, ram_style="distributed")
    )
    assert "weight_format must be dense or sfcsr" in bench_mvau.validate(
        _sparse(weight_format="csr")
    )
    assert "standalone thresholds" in bench_mvau.validate(_sparse(act="UINT4"))
    # bipolar weights are never zero, bipolar activations are fine
    assert "does not support BIPOLAR weights" in bench_mvau.validate(_sparse(wdt="BIPOLAR"))
    assert bench_mvau.validate(_sparse(idt="BIPOLAR")) is None


def test_sparse_core_is_not_bound_by_the_dsp_datapath():
    # unsigned and narrow operands, which the DSP-based RTL MVAU rejects
    for overrides in ({"wdt": "UINT4"}, {"wdt": "INT2", "idt": "UINT2"}, {"idt": "UINT8"}):
        assert bench_mvau.validate(_sparse(**overrides)) is None
    assert "only supports signed weights" in bench_mvau.validate(
        _sparse(wdt="UINT4", weight_format="dense")
    )


def test_dense_variants_take_no_sparse_core_parameters():
    # absent and None mean dense, as for every run recorded before the parameter existed
    dense = _sparse()
    del dense["weight_format"]
    assert bench_mvau.validate(dense) is None
    assert bench_mvau.validate(_sparse(weight_format=None)) is None
    assert bench_mvau.validate(_sparse(weight_format="dense")) is None
    assert "res_type must be unset" in bench_mvau.validate(
        _sparse(weight_format="dense", res_type="lut")
    )
    assert "res_type must be unset" in bench_mvau.validate(
        _sparse(weight_format=None, backend="hls", res_type="lut")
    )
    # the sampler keeps drawing dense MVAUs only
    assert "weight_format" not in bench_mvau.param_space()


def test_sparse_core_model():
    import numpy as np
    from qonnx.custom_op.registry import getCustomOp

    from finn.util.sfcsr import sfcsr_group_beats

    part = "xczu28dr-ffvg1517-2-e"
    np.random.seed(bench_mvau.SEED)  # noqa: NPY002
    model, info = bench_mvau.make_model(_sparse(), part)
    node = model.graph.node[0]
    inst = getCustomOp(node)
    weights = model.get_initializer(node.input[1])
    beats = int(sfcsr_group_beats(weights.T, 4, 8).sum())
    assert node.op_type == "MVAU_rtl"
    assert inst.get_nodeattr("weight_format") == "sfcsr"
    assert inst.get_nodeattr("resType") == "lut"
    assert (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")) == (4, 8)
    assert inst.get_nodeattr("sfcsr_beats") == beats == info["sfcsr_beats"]
    assert info["dense_steps"] == 128 > beats
    # 8 x 8 input vectors per frame
    assert inst.get_exp_cycles() == 64 * max(8, beats)

    np.random.seed(bench_mvau.SEED)  # noqa: NPY002
    dsp_model, _ = bench_mvau.make_model(_sparse(res_type="dsp"), part)
    assert getCustomOp(dsp_model.graph.node[0]).get_nodeattr("resType") == "dsp"

    # regrouped rows: fewer beats or as many
    np.random.seed(bench_mvau.SEED)  # noqa: NPY002
    regrouped_model, regrouped_info = bench_mvau.make_model(_sparse(sfcsr_regroup=True), part)
    regrouped = getCustomOp(regrouped_model.graph.node[0])
    regrouped_beats = int(sfcsr_group_beats(weights.T, 4, 8, regroup=True).sum())
    assert inst.get_nodeattr("sfcsr_regroup") == 0
    assert regrouped.get_nodeattr("sfcsr_regroup") == 1
    assert regrouped.get_nodeattr("sfcsr_beats") == regrouped_beats <= beats
    assert (
        info["sfcsr_beats_regrouped"] == regrouped_info["sfcsr_beats_regrouped"] == regrouped_beats
    )
    assert "sfcsr_regroup must be unset" in bench_mvau.validate(
        _sparse(weight_format=None, sfcsr_regroup=True)
    )
    assert bench_mvau.validate(_sparse(sfcsr_regroup=True)) is None

    # the dense variants of the same matrix log the same beats for comparison
    for backend in ("rtl", "hls"):
        np.random.seed(bench_mvau.SEED)  # noqa: NPY002
        dense_model, dense_info = bench_mvau.make_model(
            _sparse(weight_format=None, backend=backend), part
        )
        dense_node = dense_model.graph.node[0]
        assert dense_node.op_type == "MVAU_" + backend
        assert np.array_equal(dense_model.get_initializer(dense_node.input[1]), weights)
        assert (dense_info["dense_steps"], dense_info["sfcsr_beats"]) == (128, beats)
        assert getCustomOp(dense_node).get_exp_cycles() == 64 * 128
    # bipolar weights have no SF-CSR form
    _, bipolar_info = bench_mvau.make_model(_params(mem_mode="internal_embedded"), part)
    assert "sfcsr_beats" not in bipolar_info

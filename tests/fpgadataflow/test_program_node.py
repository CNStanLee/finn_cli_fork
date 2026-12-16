"""Tests for fused nodes that compute a whole program traced by alkaid, and the HGQ import."""

import pytest

import json
import numpy as np
import os
import qonnx.core.onnx_exec as oxe
from collections.abc import Iterator
from pathlib import Path
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
from finn.custom_op.fpgadataflow.rtl.da_codegen import (
    program_formats,
    program_from_string,
    program_to_string,
)
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.hgq_import import program_model
from tests.fpgadataflow.test_specialize_sparse_mvau import PART

N_IN, N_OUT = 12, 4


def make_program() -> tuple[object, np.ndarray, np.ndarray]:
    """Return a small fixed-point program as HGQ produces them: inputs with fractional bits of
    their own, a sparse layer, a wrapping activation of a few bits and a second layer with
    fractional outputs; and the signed, integer and fractional bits of every input."""
    from alkaid.trace import FVArray, HWConfig, trace

    rng = np.random.default_rng(0)
    k = rng.integers(0, 2, N_IN)
    i = rng.integers(1, 4, N_IN)
    f = rng.integers(0, 4, N_IN)
    inp = FVArray.from_kif(k, i, f, HWConfig(1, 1, -1), 0.0, {"hard_dc": 2})
    w0 = (rng.integers(-15, 16, (N_IN, 16)) * (rng.random((N_IN, 16)) < 0.4) / 8).astype(np.float32)
    w1 = (rng.integers(-7, 8, (16, N_OUT)) / 4).astype(np.float32)
    h = (inp @ w0).quantize(
        k=np.zeros(16, dtype=int),
        i=np.full(16, 2),
        f=np.full(16, 2),
        overflow_mode="WRAP",
        round_mode="TRN",
    )
    out = h @ w1 + 0.125
    return trace(inp, out), np.stack([k, i, f])


def random_inputs(kif: np.ndarray, n: int, seed: int = 1) -> np.ndarray:
    """Return fixed-point inputs of the given formats."""
    rng = np.random.default_rng(seed)
    k, i, f = kif
    lo = np.where(k == 1, -(2.0**i), 0)
    steps = rng.integers(0, 2.0 ** (i + f + k), (n, len(k)))
    return lo + steps * 2.0**-f


@pytest.fixture
def build_dir() -> Iterator[Path]:
    """Provide a scratch directory for a build."""
    path = make_build_dir("test_program_node_")
    yield Path(path)
    robust_rmtree(path)


@pytest.mark.fpgadataflow
def test_program_survives_the_node_attribute() -> None:
    comb, kif = make_program()
    x = random_inputs(kif, 500)
    again = program_from_string(program_to_string(comb))
    assert np.array_equal(np.asarray(again.predict(x)), np.asarray(comb.predict(x)))
    (ki, ii, fi), (ko, io, fo) = program_formats(comb)
    assert (ki, ii, fi) == (bool(kif[0].max()), int(kif[1].max()), int(kif[2].max()))
    assert fo > 0  # the outputs have fractional bits, as the bias of 1/8 makes them


@pytest.mark.fpgadataflow
def test_program_model_computes_the_program() -> None:
    comb, kif = make_program()
    model = program_model(comb).transform(SetExecMode("cppsim"))
    assert [n.op_type for n in model.graph.node] == ["Mul", "FusedLayers_rtl", "Mul"]
    inst = getCustomOp(model.graph.node[1])
    assert inst.get_nodeattr("da_cost") > 0 and inst.get_nodeattr("da_latency_cycles") > 0
    x = random_inputs(kif, 200)
    expected = np.asarray(comb.predict(x)).reshape(200, N_OUT)
    for row, want in zip(x, expected, strict=True):
        got = oxe.execute_onnx(model, {"global_in": row[None].astype(np.float32)})["global_out"]
        assert np.array_equal(got[0], want)


@pytest.mark.fpgadataflow
def test_program_model_builds_to_estimates(build_dir: Path) -> None:
    comb, _ = make_program()
    model_file = build_dir / "program.onnx"
    program_model(comb).save(str(model_file))
    cfg = build_cfg.DataflowBuildConfig(
        output_dir=str(build_dir / "output"),
        synth_clk_period_ns=5.0,
        fpga_part=PART,
        steps=[
            "step_create_dataflow_partition",
            "step_apply_folding_config",
            "step_generate_estimate_reports",
        ],
        generate_outputs=[build_cfg.DataflowOutputType.ESTIMATE_REPORTS],
        save_intermediate_models=True,
    )
    assert build.build_dataflow_cfg(str(model_file), cfg) == 0
    output = build_dir / "output"
    dataflow = ModelWrapper(
        str(output / "intermediate_models" / "step_generate_estimate_reports.onnx")
    )
    assert [n.op_type for n in dataflow.graph.node] == ["FusedLayers_rtl"]
    resources = json.loads((output / "report" / "estimate_layer_resources.json").read_text())
    assert resources["total"]["LUT"] > 0 and resources["total"]["DSP"] == 0
    cycles = json.loads((output / "report" / "estimate_layer_cycles.json").read_text())
    assert list(cycles.values()) == [1]


@pytest.mark.fpgadataflow
def test_import_hgq_model_is_bit_exact() -> None:
    os.environ.setdefault("KERAS_BACKEND", "torch")
    keras = pytest.importorskip("keras")
    hgq_layers = pytest.importorskip("hgq.layers")
    from finn.util.hgq_import import import_hgq_model

    keras.utils.set_random_seed(0)
    model = keras.Sequential(
        [
            keras.Input((N_IN,)),
            hgq_layers.QDense(16, activation="relu"),
            hgq_layers.QDense(N_OUT),
        ]
    )
    x = np.random.default_rng(2).normal(size=(100, N_IN)).astype(np.float32)
    expected = np.asarray(model.predict(x, verbose=0))
    xq = keras.ops.convert_to_numpy(model.layers[0].iq(keras.ops.convert_to_tensor(x)))
    finn_model = import_hgq_model(model).transform(SetExecMode("cppsim"))
    for row, want in zip(xq, expected, strict=True):
        got = oxe.execute_onnx(finn_model, {"global_in": row[None].astype(np.float32)})
        assert np.array_equal(got["global_out"][0], want)


@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_program_node_rtlsim() -> None:
    """The RTL simulation of a program node computes the program."""
    from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
    from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
    from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim

    comb, kif = make_program()
    model = program_model(comb)
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(PART, 5.0))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())
    x = random_inputs(kif, 5, seed=3)
    expected = np.asarray(comb.predict(x)).reshape(5, N_OUT)
    for row, want in zip(x, expected, strict=True):
        got = oxe.execute_onnx(model, {"global_in": row[None].astype(np.float32)})["global_out"]
        assert np.array_equal(got[0], want)

"""Tests for the ``weight_sparsity`` analysis pass and its report among the estimate reports."""

import pytest

import json
import numpy as np
from onnx import NodeProto, TensorProto, helper
from pathlib import Path
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.basic import qonnx_make_model

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
from finn.analysis.fpgadataflow.weight_sparsity import (
    block_sparsity,
    matrix_sparsity,
    weight_sparsity,
    zero_fraction,
)
from finn.util.basic import make_build_dir, robust_rmtree

# Weight matrix with one row per output: row 1 and column 1 are empty, and so is the
# upper left 2x2 block.
MATRIX = np.array(
    [
        [0, 0, 1, 0],
        [0, 0, 0, 0],
        [2, 0, 0, 3],
        [0, 0, 0, 4],
    ],
    dtype=np.float32,
)

# 4 outputs (MH) and 6 inputs (MW) with 4 nonzero weights: output 2 is dead and inputs 2, 3
# and 4 are unused. With PE=2 and SIMD=3 only the block of outputs 0-1 and inputs 3-5 is
# empty.
MVAU_MATRIX = np.array(
    [
        [1, 0, 0, 0, 0, 0],
        [0, 2, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [3, 0, 0, 0, 0, 4],
    ],
    dtype=np.float32,
)


def mvau_node(
    matrix: np.ndarray, name: str = "mvau", variant: str = "hls", **attrs: int
) -> NodeProto:
    """Return an MVAU node for a weight matrix of shape (MH, MW), fully folded by default.

    The node reads the tensors ``<name>_in`` and ``<name>_weights`` and writes ``<name>_out``.
    """
    mh, mw = matrix.shape
    node_attrs = {
        "MW": mw,
        "MH": mh,
        "SIMD": 1,
        "PE": 1,
        "inputDataType": "UINT4",
        "weightDataType": "INT4",
        "outputDataType": "INT16",
        "ActVal": 0,
        "binaryXnorMode": 0,
        "noActivation": 1,
        "numInputVectors": [1],
    }
    node_attrs.update(attrs)
    return helper.make_node(
        "MVAU_" + variant,
        [name + "_in", name + "_weights"],
        [name + "_out"],
        domain="finn.custom_op.fpgadataflow." + variant,
        backend="fpgadataflow",
        name=name,
        **node_attrs,
    )


def vvau_node(matrix: np.ndarray, kernel: tuple[int, int], name: str = "vvau", **attrs: int):
    """Return a VVAU node for a weight matrix of shape (Channels, kernel height * width)."""
    node_attrs = {
        "PE": 1,
        "SIMD": 1,
        "Dim": [4, 4],
        "Channels": matrix.shape[0],
        "Kernel": list(kernel),
        "resType": "lut",
        "ActVal": 0,
        "inputDataType": "UINT4",
        "weightDataType": "INT4",
        "outputDataType": "INT16",
        "noActivation": 1,
    }
    node_attrs.update(attrs)
    return helper.make_node(
        "VVAU_hls",
        [name + "_in", name + "_weights"],
        [name + "_out"],
        domain="finn.custom_op.fpgadataflow.hls",
        backend="fpgadataflow",
        name=name,
        **node_attrs,
    )


def make_model(nodes: list[NodeProto], weights: dict[str, np.ndarray]) -> ModelWrapper:
    """Return a model of the given nodes with the given weight initializers.

    The analysis only reads node attributes and initializers, so the tensor shapes of the
    graph are left unspecified.
    """
    graph = helper.make_graph(
        nodes,
        "graph",
        [helper.make_tensor_value_info(nodes[0].input[0], TensorProto.FLOAT, None)],
        [helper.make_tensor_value_info(nodes[-1].output[0], TensorProto.FLOAT, None)],
    )
    model = ModelWrapper(qonnx_make_model(graph))
    for name, values in weights.items():
        model.set_initializer(name, values.astype(np.float32))
        model.set_tensor_datatype(name, DataType["INT4"])
    return model


def make_mvau(matrix: np.ndarray, **attrs: int) -> ModelWrapper:
    """Return a model with a single MVAU for a weight matrix of shape (MH, MW)."""
    # the MVAU stores its weights like an ONNX MatMul, as (MW, MH)
    return make_model([mvau_node(matrix, **attrs)], {"mvau_weights": matrix.T})


def naive_sparsity(matrix: np.ndarray, pe: int, simd: int) -> dict:
    """Compute the statistics of ``matrix_sparsity`` with plain loops as a reference."""
    rows, cols = matrix.shape
    zeros = sum(1 for r in range(rows) for c in range(cols) if matrix[r, c] == 0)
    row_nonzeros = [sum(1 for c in range(cols) if matrix[r, c] != 0) for r in range(rows)]
    col_nonzeros = [sum(1 for r in range(rows) if matrix[r, c] != 0) for c in range(cols)]
    zero_blocks = 0
    for row0 in range(0, rows, pe):
        for col0 in range(0, cols, simd):
            block = [matrix[r, c] for r in range(row0, row0 + pe) for c in range(col0, col0 + simd)]
            zero_blocks += all(value == 0 for value in block)
    return {
        "rows": rows,
        "cols": cols,
        "weights": rows * cols,
        "zero_weights": zeros,
        "sparsity": zeros / (rows * cols),
        "zero_rows": row_nonzeros.count(0),
        "zero_cols": col_nonzeros.count(0),
        "max_row_nonzeros": max(row_nonzeros),
        "PE": pe,
        "SIMD": simd,
        "block_sparsity": zero_blocks / ((rows // pe) * (cols // simd)),
    }


@pytest.mark.analysis
def test_zero_fraction() -> None:
    """Only exact zeros count, in tensors of any shape, and an empty tensor has none."""
    assert zero_fraction(np.array([0, 1, 0, -2])) == 0.5
    assert zero_fraction(np.zeros((2, 3, 4))) == 1.0
    assert zero_fraction(np.full((3, 3), 1e-9)) == 0.0
    assert zero_fraction(np.zeros((0, 4))) == 0.0


@pytest.mark.analysis
@pytest.mark.parametrize(
    "pe, simd, expected",
    [
        (1, 1, 0.75),  # single weights: the same as the element sparsity
        (2, 2, 0.25),  # the upper left block
        (1, 4, 0.25),  # whole rows: row 1
        (4, 1, 0.25),  # whole columns: column 1
        (2, 4, 0.0),
        (4, 4, 0.0),
    ],
)
def test_block_sparsity(pe: int, simd: int, expected: float) -> None:
    """The fraction of all-zero blocks follows the PE x SIMD grid."""
    assert block_sparsity(MATRIX, pe, simd) == expected


@pytest.mark.analysis
@pytest.mark.parametrize("pe, simd", [(3, 2), (2, 3), (0, 1), (1, 0), (-1, 1)])
def test_block_sparsity_without_block_grid(pe: int, simd: int) -> None:
    """There is no block sparsity if PE and SIMD do not divide the matrix into blocks."""
    assert block_sparsity(MATRIX, pe, simd) is None


@pytest.mark.analysis
def test_block_sparsity_of_empty_matrix() -> None:
    """An empty matrix has no blocks."""
    assert block_sparsity(np.zeros((0, 4)), 1, 1) is None


@pytest.mark.analysis
def test_matrix_sparsity() -> None:
    """All statistics of a small matrix match the values counted by hand."""
    assert matrix_sparsity(MATRIX, 2, 2) == {
        "rows": 4,
        "cols": 4,
        "weights": 16,
        "zero_weights": 12,
        "sparsity": 0.75,
        "zero_rows": 1,
        "zero_cols": 1,
        "max_row_nonzeros": 2,
        "PE": 2,
        "SIMD": 2,
        "block_sparsity": 0.25,
    }


@pytest.mark.analysis
def test_matrix_sparsity_values_are_json_serializable() -> None:
    """The statistics are plain Python numbers, so that they can be written to a report."""
    stats = matrix_sparsity(MATRIX, 2, 2)
    assert all(type(value) in (int, float) for value in stats.values())
    assert json.loads(json.dumps(stats)) == stats


@pytest.mark.analysis
@pytest.mark.parametrize(
    "rows, cols, pe, simd, density",
    [
        (8, 12, 1, 1, 0.5),
        (8, 12, 2, 3, 0.1),
        (8, 12, 4, 4, 0.02),
        (8, 12, 8, 12, 0.3),
        (16, 9, 4, 3, 0.05),
        (5, 7, 5, 1, 0.2),
        (6, 6, 2, 2, 0.0),
        (6, 6, 3, 2, 1.0),
    ],
)
def test_matrix_sparsity_matches_naive_reference(
    rows: int, cols: int, pe: int, simd: int, density: float, finn_test_seed: int
) -> None:
    """The statistics of random sparse matrices match a reference written with loops."""
    rng = np.random.default_rng(finn_test_seed)
    matrix = rng.integers(1, 8, size=(rows, cols)) * (rng.random((rows, cols)) < density)
    assert matrix_sparsity(matrix, pe, simd) == naive_sparsity(matrix, pe, simd)


@pytest.mark.analysis
def test_weight_sparsity_mvau() -> None:
    """Rows are the outputs (MH) and columns the inputs (MW) of an MVAU."""
    report = make_mvau(MVAU_MATRIX, PE=2, SIMD=3).analysis(weight_sparsity)
    assert report["mvau"] == {
        "op_type": "MVAU_hls",
        "rows": 4,
        "cols": 6,
        "weights": 24,
        "zero_weights": 20,
        "sparsity": 20 / 24,
        "zero_rows": 1,
        "zero_cols": 3,
        "max_row_nonzeros": 2,
        "PE": 2,
        "SIMD": 3,
        "block_sparsity": 0.25,
    }
    assert report["total"] == {"weights": 24, "zero_weights": 20, "sparsity": 20 / 24}


@pytest.mark.analysis
@pytest.mark.parametrize("variant", ["hls", "rtl"])
def test_weight_sparsity_covers_mvau_backends(variant: str) -> None:
    """Both specializations of the MVAU are reported."""
    model = make_model([mvau_node(MVAU_MATRIX, variant=variant)], {"mvau_weights": MVAU_MATRIX.T})
    report = model.analysis(weight_sparsity)
    assert report["mvau"]["op_type"] == "MVAU_" + variant
    assert report["mvau"]["zero_weights"] == 20


@pytest.mark.analysis
@pytest.mark.parametrize(
    "pe, simd, expected",
    [
        (1, 1, 20 / 24),
        (2, 3, 0.25),
        (4, 6, 0.0),
        (3, 6, None),  # PE does not divide MH: illegal folding, reported by folding_violations
        (2, 4, None),  # SIMD does not divide MW
    ],
)
def test_weight_sparsity_block_sparsity_follows_folding(
    pe: int, simd: int, expected: float | None
) -> None:
    """Only the block sparsity depends on the folding, and an illegal folding has none."""
    report = make_mvau(MVAU_MATRIX, PE=pe, SIMD=simd).analysis(weight_sparsity)
    assert report["mvau"]["block_sparsity"] == expected
    assert report["mvau"]["PE"] == pe
    assert report["mvau"]["SIMD"] == simd
    assert report["mvau"]["sparsity"] == 20 / 24
    assert report["mvau"]["zero_rows"] == 1
    assert report["mvau"]["zero_cols"] == 3


@pytest.mark.analysis
def test_weight_sparsity_vvau() -> None:
    """Rows are the channels and columns the kernel positions of a VVAU."""
    weights = MATRIX.reshape(4, 1, 2, 2)
    model = make_model([vvau_node(MATRIX, (2, 2), PE=2, SIMD=2)], {"vvau_weights": weights})
    report = model.analysis(weight_sparsity)
    assert report["vvau"] == {"op_type": "VVAU_hls", **matrix_sparsity(MATRIX, 2, 2)}
    assert report["vvau"]["zero_rows"] == 1
    assert report["vvau"]["block_sparsity"] == 0.25


@pytest.mark.analysis
def test_weight_sparsity_bipolar_weights_are_dense() -> None:
    """Bipolar weights are -1 or +1, never zero."""
    matrix = np.where(MVAU_MATRIX != 0, 1.0, -1.0)
    report = make_mvau(matrix, weightDataType="BIPOLAR").analysis(weight_sparsity)
    assert report["mvau"]["zero_weights"] == 0
    assert report["mvau"]["sparsity"] == 0.0


@pytest.mark.analysis
def test_weight_sparsity_binary_weights_in_xnor_mode_are_dense() -> None:
    """A stored 0 is a zero weight for binary weights, but a -1 in XNOR mode."""
    matrix = (MVAU_MATRIX != 0).astype(np.float32)
    attrs = {"weightDataType": "BINARY", "inputDataType": "BINARY"}
    binary = make_mvau(matrix, binaryXnorMode=0, **attrs).analysis(weight_sparsity)
    assert binary["mvau"]["zero_weights"] == 20
    xnor = make_mvau(matrix, binaryXnorMode=1, **attrs).analysis(weight_sparsity)
    assert xnor["mvau"]["zero_weights"] == 0
    assert xnor["mvau"]["zero_rows"] == 0
    assert xnor["mvau"]["block_sparsity"] == 0.0
    assert xnor["total"]["sparsity"] == 0.0


@pytest.mark.analysis
def test_weight_sparsity_skips_layers_without_constant_weights() -> None:
    """Layers with dynamic weights or weights of an unexpected shape are left out."""
    dynamic = make_model([mvau_node(MVAU_MATRIX)], {})
    assert dynamic.analysis(weight_sparsity) == {
        "total": {"weights": 0, "zero_weights": 0, "sparsity": 0.0}
    }
    # one set of weights per loop iteration instead of a single matrix
    stacked = make_model([mvau_node(MVAU_MATRIX)], {"mvau_weights": np.zeros((3, 6, 4))})
    assert list(stacked.analysis(weight_sparsity)) == ["total"]
    wrong_kernel = make_model(
        [vvau_node(MATRIX, (2, 2))], {"vvau_weights": MATRIX.reshape(4, 1, 1, 4)}
    )
    assert list(wrong_kernel.analysis(weight_sparsity)) == ["total"]


@pytest.mark.analysis
def test_weight_sparsity_reports_all_layers_and_total() -> None:
    """Every MVAU and VVAU is reported in graph order, other nodes are ignored."""
    first = mvau_node(MVAU_MATRIX, name="first")
    second = mvau_node(MATRIX, name="second")
    software = helper.make_node("Mul", ["second_out", "scale"], ["scaled"], name="mul")
    third = vvau_node(np.ones((4, 4)), (2, 2), name="third")
    second.input[0] = first.output[0]
    third.input[0] = software.output[0]
    model = make_model(
        [first, second, software, third],
        {
            "first_weights": MVAU_MATRIX.T,
            "second_weights": MATRIX.T,
            "scale": np.zeros((1,)),
            "third_weights": np.ones((4, 1, 2, 2)),
        },
    )
    report = model.analysis(weight_sparsity)
    assert list(report) == ["first", "second", "third", "total"]
    assert [report[name]["zero_weights"] for name in ("first", "second", "third")] == [20, 12, 0]
    assert report["total"] == {"weights": 56, "zero_weights": 32, "sparsity": 32 / 56}


@pytest.mark.analysis
def test_weight_sparsity_in_subgraphs() -> None:
    """The analysis descends into subgraphs on request."""
    body = make_mvau(MVAU_MATRIX).graph
    loop = helper.make_node("Loop", ["inp"], ["outp"], name="loop", body=body)
    graph = helper.make_graph(
        [loop],
        "graph",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, None)],
        [helper.make_tensor_value_info("outp", TensorProto.FLOAT, None)],
    )
    model = ModelWrapper(qonnx_make_model(graph))
    assert list(model.analysis(weight_sparsity)) == ["total"]
    report = model.analysis(weight_sparsity, apply_to_subgraphs=True)
    assert list(report) == ["mvau", "total"]
    assert report["total"]["zero_weights"] == 20


@pytest.mark.analysis
def test_weight_sparsity_does_not_modify_the_model() -> None:
    """The analysis leaves the weights of an XNOR mode MVAU as they are stored."""
    matrix = (MVAU_MATRIX != 0).astype(np.float32)
    model = make_mvau(matrix, binaryXnorMode=1, weightDataType="BINARY")
    before = model.model.SerializeToString()
    model.analysis(weight_sparsity)
    assert model.model.SerializeToString() == before


@pytest.mark.analysis
def test_estimate_reports_include_weight_sparsity() -> None:
    """The estimate reports of a build contain the weight sparsity of every MVAU."""
    output_dir = make_build_dir("test_weight_sparsity_")
    example = Path(__file__).parent.parent / "example_data" / "build_dataflow"
    cfg = build.DataflowBuildConfig(
        output_dir=output_dir,
        synth_clk_period_ns=10.0,
        fpga_part="xc7z020clg400-1",
        steps=build_cfg.estimate_only_dataflow_steps,
        generate_outputs=[build_cfg.DataflowOutputType.ESTIMATE_REPORTS],
    )
    try:
        assert build.build_dataflow_cfg(str(example / "model.onnx"), cfg) == 0
        report_dir = Path(output_dir) / "report"
        report = json.loads((report_dir / "weight_sparsity.json").read_text())
        cycles = json.loads((report_dir / "estimate_layer_cycles.json").read_text())
    finally:
        robust_rmtree(output_dir)
    mvau_names = [name for name in cycles if name.startswith("MVAU")]
    assert len(mvau_names) == 4
    assert list(report) == [*mvau_names, "total"]
    # the weights of this network are bipolar, stored as binary values in XNOR mode
    assert all(report[name]["sparsity"] == 0.0 for name in mvau_names)
    assert report["total"]["weights"] == sum(report[name]["weights"] for name in mvau_names)
    assert report["total"]["zero_weights"] == 0

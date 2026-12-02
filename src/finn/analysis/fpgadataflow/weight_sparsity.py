"""Analysis of the weight sparsity of matrix-vector and vector-vector layers.

Pruned networks carry many zero weights, which the hardware layers currently store and
multiply like any other weight. This module measures how sparse the constant weights of
every MVAU and VVAU are, per element, per row and column, and per block of the folded
schedule, so that the layers which could profit from a sparsity-aware implementation can
be identified from a report.
"""

import numpy as np
import onnx
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from typing import cast

from finn.custom_op.fpgadataflow.matrixvectoractivation import MVAU
from finn.custom_op.fpgadataflow.vectorvectoractivation import VVAU

SparsityStats = dict[str, int | float | str | None]


def zero_fraction(weights: np.ndarray) -> float:
    """Return the fraction of entries of a weight tensor that are exactly zero.

    An empty tensor has no zero entries, so its zero fraction is 0.
    """
    if weights.size == 0:
        return 0.0
    return float(np.count_nonzero(weights == 0)) / weights.size


def block_sparsity(matrix: np.ndarray, pe: int, simd: int) -> float | None:
    """Return the fraction of all-zero PE x SIMD blocks of a weight matrix.

    A folded MVAU or VVAU walks through its weight matrix in blocks of PE consecutive rows
    (output neurons or channels) times SIMD consecutive columns (inputs), one block per
    step of its schedule. A block without any nonzero weight is a step that contributes
    nothing to the result.

    Args:
        matrix: Weight matrix of shape (rows, cols), one row per output.
        pe: Number of rows per block.
        simd: Number of columns per block.

    Returns:
        The fraction of blocks that hold only zeros, or None if the matrix cannot be
        divided into such blocks: PE or SIMD is not positive, does not divide the
        matrix, or the matrix is empty.
    """
    rows, cols = matrix.shape
    if pe <= 0 or simd <= 0 or rows % pe != 0 or cols % simd != 0 or matrix.size == 0:
        return None
    used = (matrix != 0).reshape(rows // pe, pe, cols // simd, simd).any(axis=(1, 3))
    return float(np.count_nonzero(~used)) / used.size


def matrix_sparsity(matrix: np.ndarray, pe: int, simd: int) -> SparsityStats:
    """Return the sparsity statistics of a weight matrix for a given folding.

    Args:
        matrix: Weight matrix of shape (rows, cols), one row per output.
        pe: PE folding attribute of the layer, the number of rows processed in parallel.
        simd: SIMD folding attribute of the layer, the number of columns processed in
            parallel.

    Returns:
        A dictionary with the following entries.

        * ``rows``, ``cols``: shape of the matrix.
        * ``weights``, ``zero_weights``: total number of weights and how many are zero.
        * ``sparsity``: ``zero_weights / weights``.
        * ``zero_rows``: rows without any nonzero weight, i.e. outputs that do not depend
          on the input.
        * ``zero_cols``: columns without any nonzero weight, i.e. inputs that no output
          depends on.
        * ``max_row_nonzeros``: largest number of nonzero weights in a single row.
        * ``PE``, ``SIMD``: the folding that ``block_sparsity`` refers to.
        * ``block_sparsity``: see :func:`block_sparsity`.
    """
    nonzero = matrix != 0
    row_nonzeros = nonzero.sum(axis=1)
    num_nonzero = int(row_nonzeros.sum())
    return {
        "rows": int(matrix.shape[0]),
        "cols": int(matrix.shape[1]),
        "weights": int(matrix.size),
        "zero_weights": int(matrix.size) - num_nonzero,
        "sparsity": zero_fraction(matrix),
        "zero_rows": int(np.count_nonzero(row_nonzeros == 0)),
        "zero_cols": int(np.count_nonzero(~nonzero.any(axis=0))),
        "max_row_nonzeros": int(row_nonzeros.max()) if row_nonzeros.size else 0,
        "PE": int(pe),
        "SIMD": int(simd),
        "block_sparsity": block_sparsity(matrix, pe, simd),
    }


def _weight_matrix(model: ModelWrapper, inst: MVAU | VVAU) -> np.ndarray | None:
    """Return the constant weights of a layer as a matrix with one row per output.

    Returns None if the weights are not a constant of the shape the layer expects, e.g.
    because they are a dynamic input or streamed from outside of the layer.
    """
    weights = model.get_initializer(inst.onnx_node.input[1])
    if weights is None:
        return None
    if isinstance(inst, MVAU):
        # stored like the weights of an ONNX MatMul, (inputs, outputs)
        if weights.shape != (inst.mw, inst.mh):
            return None
        matrix = weights.T
        if inst.binary_xnor_mode == 1:
            # binary weights stand for the bipolar values -1 and +1, so that a stored 0
            # is a weight of -1 and not a zero weight
            matrix = 2 * matrix - 1
        return matrix
    k_h, k_w = inst.kernel
    if weights.shape != (inst.channels, 1, k_h, k_w):
        return None
    return weights.reshape(inst.channels, k_h * k_w)


def _layer_sparsity(model: ModelWrapper, apply_to_subgraphs: bool) -> dict[str, SparsityStats]:
    """Return the sparsity statistics of the MVAU and VVAU nodes of a model by node name."""
    stats: dict[str, SparsityStats] = {}
    for node in model.graph.node:
        if node.domain.startswith("finn.custom_op.fpgadataflow"):
            inst = getCustomOp(node)
            if isinstance(inst, (MVAU, VVAU)):
                matrix = _weight_matrix(model, inst)
                if matrix is not None:
                    stats[node.name] = {
                        "op_type": node.op_type,
                        **matrix_sparsity(matrix, inst.pe, inst.simd),
                    }
        if apply_to_subgraphs:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    subgraph = model.make_subgraph_modelwrapper(attr.g)
                    stats.update(_layer_sparsity(subgraph, apply_to_subgraphs=True))
    return stats


def weight_sparsity(
    model: ModelWrapper, apply_to_subgraphs: bool = False
) -> dict[str, SparsityStats]:
    """Report the weight sparsity of all MVAU and VVAU layers with constant weights.

    The weights of a layer are viewed as a matrix with one row per output and one column
    per input: (MH, MW) for an MVAU, (Channels, kernel height * kernel width) for a VVAU.
    Only exact zeros count as zero weights. Bipolar weights are therefore never sparse,
    which includes the binary weights of an MVAU in XNOR mode.

    Returns {node name : statistics} with the entries described in
    :func:`matrix_sparsity` plus the ``op_type`` of the node, and under the key "total"
    the ``weights``, ``zero_weights`` and ``sparsity`` of all reported layers together.
    Layers whose weights are not a constant of the expected shape (dynamic or externally
    streamed weights) are left out. Ensure that all nodes have unique names (by calling
    the GiveUniqueNodeNames transformation) prior to calling this analysis pass.

    ``block_sparsity`` depends on the folding of a layer, so it is only meaningful after
    PE and SIMD have been set. All other entries are properties of the weights alone.

    With apply_to_subgraphs=True the pass descends into subgraphs (e.g. FINNLoop bodies).
    """
    stats = _layer_sparsity(model, apply_to_subgraphs)
    total_weights = sum(cast("int", layer["weights"]) for layer in stats.values())
    total_zeros = sum(cast("int", layer["zero_weights"]) for layer in stats.values())
    stats["total"] = {
        "weights": total_weights,
        "zero_weights": total_zeros,
        "sparsity": total_zeros / total_weights if total_weights else 0.0,
    }
    return stats

"""Analysis pass that reports which matrix layers carry lane-aligned N:M sparsity at their folding.

See :mod:`finn.util.lane_nm` for the pattern. For every MVAU with constant weights the report
gives the density of its weights, the finest N:M pattern along the lanes that the weights satisfy
at the layer's SIMD, and the *fill*: the share of multiplier cycles of the sparse RTL MVU that do
work at its folding: 1.0 for a lane N:M pattern, less for unstructured sparsity, the less the
fewer input words a layer has (random pruning to 25 %: about 0.4 for 64 inputs at SIMD 8 and PE 4,
0.8 for 4608 inputs at SIMD 12 and PE 8).
"""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Any

from finn.util.basic import getHWCustomOp
from finn.util.lane_nm import slot_fill

if TYPE_CHECKING:
    from qonnx.core.modelwrapper import ModelWrapper

GROUP_SIZES = (2, 4, 8, 16)


def lane_nm_pattern(nonzero: np.ndarray, simd: int, pe: int = 1) -> dict[str, Any]:
    """Finest lane N:M pattern of a nonzero pattern (out, cols) at stride ``simd``.

    Tries the group sizes M of :data:`GROUP_SIZES` that split the input words of a lane and
    takes N as the most nonzeros in any group; returns the pattern with the smallest N / M
    (``None`` if no M below the density splits the input words) and the fill of the slots at this
    folding (:func:`finn.util.lane_nm.slot_fill`).
    """
    rows, cols = nonzero.shape
    best = None
    if cols % simd == 0:
        words = cols // simd
        for m in GROUP_SIZES:
            if words % m:
                continue
            n = max(int(nonzero.reshape(rows, words // m, m, simd).sum(axis=2).max()), 1)
            if n < m and (best is None or n * best[1] < best[0] * m):
                best = (n, m)
    foldable = cols % simd == 0 and rows % pe == 0
    return {
        "pattern": None if best is None else f"{best[0]}:{best[1]}",
        "fill": slot_fill(nonzero, simd, pe) if foldable else None,
    }


def lane_nm_report(model: ModelWrapper) -> dict[str, dict[str, Any]]:
    """For every MVAU (HLS or RTL) with constant weights: its size, folding, implementation,
    weight density, how the sparse MVU reorders its inputs (``reorder``, the value of
    ``sfcsr_reorder``), the finest lane N:M pattern at its SIMD (``pattern``, ``None`` if there
    is none) and the fill of the sparse MVU's multipliers at that SIMD, both for the inputs in
    the order the sparse MVU stores them."""
    report: dict[str, dict[str, Any]] = {}
    for node in model.graph.node:
        if not node.op_type.startswith("MVAU"):
            continue
        weights = model.get_initializer(node.input[1])
        if weights is None:
            continue
        inst = getHWCustomOp(node)
        simd = int(inst.get_nodeattr("SIMD"))
        pe = int(inst.get_nodeattr("PE"))
        nonzero = np.asarray(weights).T != 0  # (MH, MW): rows are outputs
        reorder: list[int] = []
        if node.op_type == "MVAU_rtl" and inst.get_nodeattr("weight_format") == "sfcsr":
            # the pattern and the fill of the inputs in the order the core stores them
            reorder = list(inst.get_nodeattr("sfcsr_reorder"))
            order = inst.sfcsr_input_order()
            if order is not None:
                nonzero = nonzero[:, order]
        entry: dict[str, Any] = {
            "rows": int(nonzero.shape[0]),
            "cols": int(nonzero.shape[1]),
            "PE": pe,
            "SIMD": simd,
            "op_type": node.op_type,
            "weight_format": (
                inst.get_nodeattr("weight_format") if node.op_type == "MVAU_rtl" else "dense"
            ),
            "density": float(nonzero.mean()),
            "reorder": reorder,
        }
        entry.update(lane_nm_pattern(nonzero, simd, pe))
        report[node.name] = entry
    return report

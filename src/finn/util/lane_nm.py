"""Lane-aligned N:M sparsity: pruning that the folded sparse MVU runs without idle slots.

A folded matrix layer receives its ``cols`` inputs as input words of SIMD elements: input ``c`` is
lane ``c % SIMD`` of input word ``c // SIMD``. The sparse RTL MVU (``MVAU_rtl`` with
``weight_format=sfcsr``, see :mod:`finn.util.sfcsr`) has one multiplier, a *slot*, per row of a
row group and per lane, and a slot handles the nonzero weights of its row in the columns of its
lane, one per cycle. The busiest slot sets the number of cycles, so the layer is only efficient if
every slot gets the same number of weights. Unstructured pruning does not give that, and neither
does the usual N:M pattern, which groups adjacent inputs.

A lane N:M mask of *stride* ``S`` does. Take the inputs of one output that share a lane at stride
``S``, i.e. the inputs ``l, l + S, l + 2S, ...``, cut them into groups of ``M`` and keep ``N``
weights in every group. Then for ``SIMD = S`` and for every SIMD that divides ``S``, every slot
handles exactly ``cols / SIMD * N / M`` weights. Since all slots advance through the groups in
step, the sparse MVU can also store a weight with its place inside its group instead of the index
of its input word (``sparse_mvau_short_index``).

Choose ``S`` as the largest SIMD the layer may be folded with. The layer then needs ``N / M`` of
the cycles of the dense layer at the same folding, or reaches the same throughput with ``N / M``
of its multipliers, and the build flow (``enable_sparse_mvau``) picks this up by itself.

Input order. FINN lowers a convolution weight of shape (out, in, kh, kw) to a matrix with the
inputs in the order (ky, kx, channel), channel running fastest: ``c = (ky * kw + kx) * in +
channel``. A linear weight (out, in) has ``c = in``. The functions here take the weights as a
training framework holds them and do this reordering themselves.

Usage while training (PyTorch, e.g. Brevitas)::

    from finn.util.lane_nm import apply_lane_nm_

    for epoch in range(epochs):
        for x, y in loader:
            ...
            optimizer.step()
            for layer in folded_layers:  # layers that will be folded in hardware
                apply_lane_nm_(layer.weight, n=1, m=4, stride=12)

and after export, :func:`finn.analysis.fpgadataflow.lane_nm_report.lane_nm_report` (written by the
build flow as ``lane_nm_report.json`` with ``enable_sparse_mvau``) tells which layers carry the
pattern at their folding.
"""

from __future__ import annotations

import numpy as np
from typing import Any

from finn.util.sfcsr import sfcsr_group_beats

__all__ = [
    "apply_lane_nm_",
    "check_lane_nm",
    "default_stride",
    "find_lane_nm",
    "finn_matrix",
    "from_finn_matrix",
    "lane_nm_mask",
    "slot_fill",
]


def _to_numpy(w: Any) -> np.ndarray:
    return w.detach().cpu().numpy() if hasattr(w, "detach") else np.asarray(w)


def finn_matrix(weight: Any) -> np.ndarray:
    """Weight (out, in) or (out, in, kh, kw) as a matrix (out, cols) with the columns in FINN's
    input order."""
    w = _to_numpy(weight)
    if w.ndim == 2:
        return w
    if w.ndim == 4:
        return w.transpose(0, 2, 3, 1).reshape(w.shape[0], -1)
    raise ValueError(
        f"expected a linear (out, in) or convolution (out, in, kh, kw) weight, got shape {w.shape}"
    )


def from_finn_matrix(matrix: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Inverse of :func:`finn_matrix` for a weight of the given shape."""
    if len(shape) == 2:
        return matrix.reshape(shape)
    out, cin, kh, kw = shape
    return matrix.reshape(out, kh, kw, cin).transpose(0, 3, 1, 2)


def _check_split(cols: int, m: int, stride: int) -> None:
    if stride < 1 or cols % stride or (cols // stride) % m:
        raise ValueError(
            f"{cols} inputs do not split into lanes of stride {stride} "
            f"with groups of {m} input words"
        )


def default_stride(cols: int, m: int, weight_bits: int, wwidth_max: int = 36) -> int | None:
    """Largest stride that FINN's default limit on the weight word of a row allows
    (``SIMD * weight_bits <= mvau_wwidth_max``) and for which the ``cols / stride`` input words of
    a lane split into groups of M. None if there is none."""
    for s in range(min(cols, max(1, wwidth_max // weight_bits)), 0, -1):
        if cols % s == 0 and (cols // s) % m == 0:
            return s
    return None


def lane_nm_mask(weight: Any, n: int, m: int, stride: int, score: Any = None) -> Any:
    """Boolean mask of the shape of ``weight`` that keeps the N weights of the largest score
    (default: magnitude) in every group of M inputs of an output and a lane at the stride.

    Returns a ``torch.BoolTensor`` on the device of ``weight`` if that is a torch tensor (computed
    with torch on that device, cheap enough for every training step), a numpy array otherwise.
    """
    if not 0 < n <= m:
        raise ValueError(f"need 0 < N <= M, got {n}:{m}")
    if hasattr(weight, "detach"):
        return _mask_torch(weight, n, m, stride, score)
    w = _to_numpy(weight)
    s = np.abs(finn_matrix(w)) if score is None else finn_matrix(_to_numpy(score))
    rows, cols = s.shape
    _check_split(cols, m, stride)
    # (rows, groups, M input words, stride lanes) with the M members of a group last
    groups = s.reshape(rows, cols // stride // m, m, stride).transpose(0, 1, 3, 2)
    order = np.argsort(-groups, axis=-1, kind="stable")
    keep = np.zeros(groups.shape, dtype=bool)
    np.put_along_axis(keep, order[..., :n], True, axis=-1)
    return from_finn_matrix(keep.transpose(0, 1, 3, 2).reshape(rows, cols), w.shape)


def _mask_torch(weight: Any, n: int, m: int, stride: int, score: Any = None) -> Any:
    import torch

    s = weight.detach().abs() if score is None else score.detach()
    if s.dim() == 4:
        s = s.permute(0, 2, 3, 1).reshape(s.shape[0], -1)
    elif s.dim() != 2:
        raise ValueError(
            "expected a linear (out, in) or convolution (out, in, kh, kw) weight, "
            f"got shape {tuple(weight.shape)}"
        )
    rows, cols = s.shape
    _check_split(cols, m, stride)
    groups = s.reshape(rows, cols // stride // m, m, stride).transpose(2, 3)
    idx = groups.topk(n, dim=-1).indices
    keep = torch.zeros_like(groups, dtype=torch.bool).scatter_(-1, idx, True)
    mask = keep.transpose(2, 3).reshape(rows, cols)
    if weight.dim() == 4:
        out, cin, kh, kw = weight.shape
        mask = mask.reshape(out, kh, kw, cin).permute(0, 3, 1, 2)
    return mask.contiguous()


def check_lane_nm(weight: Any, n: int, m: int, stride: int) -> dict[str, Any]:
    """Check the nonzero pattern of a weight against lane N:M at the stride.

    Returns ``ok`` (no group holds more than N nonzeros), ``max_per_group``, the ``density`` and
    ``fill`` for every SIMD that divides the stride: the share of multiplier cycles of the sparse
    MVU that do work (1.0 is the best possible) if the layer is folded with that SIMD and PE = 1.
    """
    nz = finn_matrix(_to_numpy(weight)) != 0
    rows, cols = nz.shape
    _check_split(cols, m, stride)
    per_group = nz.reshape(rows, cols // stride // m, m, stride).sum(axis=2)
    fill = {}
    for simd in (d for d in range(1, stride + 1) if stride % d == 0):
        fill[simd] = slot_fill(nz, simd)
    return {
        "ok": bool(per_group.max() <= n),
        "max_per_group": int(per_group.max()),
        "density": float(nz.mean()),
        "fill": fill,
    }


def find_lane_nm(
    weight: Any, strides: Any, group_sizes: tuple[int, ...] = (2, 4, 8, 16)
) -> tuple[int, int, int] | None:
    """Find the lane N:M pattern a weight satisfies with the fewest weights per group.

    Tries every stride of ``strides`` and every group size M that splits the inputs of a lane
    at that stride, and takes N as the most nonzeros of any group. Returns ``(N, M, stride)``
    with the smallest N / M below one, among those the smallest M (the shortest windows of
    short indices) and then the largest stride, or None if no stride and group size give
    N < M. 1:4 weights also hold 2:8 at the same stride, and some at twice the stride, so
    that the finest pattern is the one they were pruned to. Weights pruned at a stride that the
    folding does not divide can still be processed without idle slots by reordering their
    inputs, see :func:`finn.util.sfcsr.lane_block_order`.
    """
    nz = finn_matrix(_to_numpy(weight)) != 0
    rows, cols = nz.shape
    best: tuple[tuple[float, int, int], tuple[int, int, int]] | None = None
    for stride in strides:
        if stride < 1 or cols % stride:
            continue
        for m in group_sizes:
            if (cols // stride) % m:
                continue
            n = max(int(nz.reshape(rows, cols // stride // m, m, stride).sum(axis=2).max()), 1)
            key = (n / m, m, -stride)
            if n < m and (best is None or key < best[0]):
                best = (key, (n, m, stride))
    return None if best is None else best[1]


def slot_fill(nonzero: np.ndarray, simd: int, pe: int = 1) -> float:
    """Share of the multiplier slots of the sparse MVU that do work in its beats, for a nonzero
    pattern (out, cols) folded with this SIMD and PE (rows in their order, not regrouped): the
    nonzeros divided by ``PE * SIMD`` times the beats, where a row group takes as many beats as
    the fullest slot of its rows has nonzeros, at least one."""
    rows, cols = nonzero.shape
    if cols % simd or rows % pe:
        raise ValueError(f"a {rows}x{cols} matrix cannot be folded with PE={pe}, SIMD={simd}")
    beats = int(sfcsr_group_beats(nonzero, pe, simd).sum())
    return float(np.count_nonzero(nonzero) / (beats * simd * pe))


def apply_lane_nm_(weight: Any, n: int, m: int, stride: int, score: Any = None) -> Any:
    """Zero the weights of a torch parameter outside the lane N:M mask in place and return the
    mask, to be called after every optimizer step."""
    mask = lane_nm_mask(weight, n, m, stride, score)
    weight.data.mul_(mask.to(weight.dtype))
    return mask

"""Lane-direction N:M masks for the folded sparse core of FINN+ (SF-CSR).

No FINN dependency: numpy only, torch tensors are accepted and returned as such.

A folded matrix layer receives its ``cols`` inputs as input words of SIMD elements: input
``c`` is lane ``c % SIMD`` of input word ``c // SIMD``. The sparse core has one multiplier
(a *slot*) per row of a row group and per lane, and a slot handles the nonzero weights of
its row in the columns of its lane, one per cycle. It is only efficient if every slot gets
the same number of weights.

A lane N:M mask of *stride* S guarantees that. Take the inputs of one output and one lane
at stride S, i.e. the inputs ``l, l + S, l + 2S, ...``; cut them into groups of M; keep N
weights in every group. Then for SIMD = S and for every SIMD that divides S, every slot
handles exactly ``cols / SIMD * N / M`` weights: no multiplier ever idles.

Input order. FINN lowers a convolution weight of shape (out, in, kh, kw) to a matrix with
the inputs in the order (ky, kx, channel), channel running fastest:
``c = (ky * kw + kx) * in + channel``. A linear weight (out, in) has ``c = in``.
"""
from __future__ import annotations

import numpy as np

__all__ = ["finn_matrix", "from_finn_matrix", "default_stride", "lane_nm_mask", "check_lane_nm", "apply_"]


def _to_numpy(w):
    return w.detach().cpu().numpy() if hasattr(w, "detach") else np.asarray(w)


def finn_matrix(weight) -> np.ndarray:
    """Weight (out, in) or (out, in, kh, kw) as a matrix (out, cols) with the columns in
    FINN's input order."""
    w = _to_numpy(weight)
    if w.ndim == 2:
        return w
    if w.ndim == 4:
        return w.transpose(0, 2, 3, 1).reshape(w.shape[0], -1)
    raise ValueError(f"expected a linear (out, in) or convolution (out, in, kh, kw) weight, got shape {w.shape}")


def from_finn_matrix(matrix: np.ndarray, shape) -> np.ndarray:
    """Inverse of :func:`finn_matrix` for a weight of the given shape."""
    if len(shape) == 2:
        return matrix.reshape(shape)
    out, cin, kh, kw = shape
    return matrix.reshape(out, kh, kw, cin).transpose(0, 3, 1, 2)


def default_stride(cols: int, m: int, weight_bits: int, wwidth_max: int = 36) -> int | None:
    """Largest stride that FINN's default limit on the weight word of a row allows
    (SIMD * weight_bits <= mvau_wwidth_max) and for which the cols / stride input words of
    a lane split into groups of M. None if there is none."""
    for s in range(min(cols, max(1, wwidth_max // weight_bits)), 0, -1):
        if cols % s == 0 and (cols // s) % m == 0:
            return s
    return None


def lane_nm_mask(weight, n: int, m: int, stride: int, score=None):
    """Boolean mask of the shape of ``weight`` that keeps the N weights of the largest score
    (default: magnitude) in every group of M inputs of an output and a lane at the stride.

    Returns a torch.BoolTensor on the device of ``weight`` if that is a torch tensor (computed
    with torch on that device, cheap enough to call in every training step), a numpy array
    otherwise.
    """
    if not 0 < n <= m:
        raise ValueError(f"need 0 < N <= M, got {n}:{m}")
    if hasattr(weight, "detach"):
        return _mask_torch(weight, n, m, stride, score)
    w = _to_numpy(weight)
    s = np.abs(finn_matrix(w)) if score is None else finn_matrix(_to_numpy(score))
    rows, cols = s.shape
    if cols % stride or (cols // stride) % m:
        raise ValueError(f"{cols} inputs do not split into lanes of stride {stride} with groups of {m} input words")
    # (rows, groups, M words, stride lanes) -> the M members of a group last
    groups = s.reshape(rows, cols // stride // m, m, stride).transpose(0, 1, 3, 2)
    order = np.argsort(-groups, axis=-1, kind="stable")
    keep = np.zeros(groups.shape, dtype=bool)
    np.put_along_axis(keep, order[..., :n], True, axis=-1)
    return from_finn_matrix(keep.transpose(0, 1, 3, 2).reshape(rows, cols), w.shape)


def _mask_torch(weight, n: int, m: int, stride: int, score=None):
    import torch

    s = weight.detach().abs() if score is None else score.detach()
    if s.dim() == 4:
        s = s.permute(0, 2, 3, 1).reshape(s.shape[0], -1)
    elif s.dim() != 2:
        raise ValueError(f"expected a linear (out, in) or convolution (out, in, kh, kw) weight, got shape {tuple(weight.shape)}")
    rows, cols = s.shape
    if cols % stride or (cols // stride) % m:
        raise ValueError(f"{cols} inputs do not split into lanes of stride {stride} with groups of {m} input words")
    groups = s.reshape(rows, cols // stride // m, m, stride).transpose(2, 3)
    keep = torch.zeros_like(groups, dtype=torch.bool).scatter_(-1, groups.topk(n, dim=-1).indices, True)
    mask = keep.transpose(2, 3).reshape(rows, cols)
    if weight.dim() == 4:
        out, cin, kh, kw = weight.shape
        mask = mask.reshape(out, kh, kw, cin).permute(0, 3, 1, 2)
    return mask.contiguous()


def check_lane_nm(weight, n: int, m: int, stride: int) -> dict:
    """Check the nonzero pattern of a weight against lane N:M at the stride.

    Returns ``ok`` (no group holds more than N nonzeros), the largest number of nonzeros in
    a group, the density, and ``fill`` for every SIMD that divides the stride: the share of
    multiplier cycles of the sparse core that do work (1.0 is the best possible) if the
    layer is folded with that SIMD and PE = 1.
    """
    nz = finn_matrix(_to_numpy(weight)) != 0
    rows, cols = nz.shape
    if cols % stride or (cols // stride) % m:
        raise ValueError(f"{cols} inputs do not split into lanes of stride {stride} with groups of {m} input words")
    per_group = nz.reshape(rows, cols // stride // m, m, stride).sum(axis=2)
    fill = {}
    for simd in (d for d in range(1, stride + 1) if stride % d == 0):
        per_slot = nz.reshape(rows, cols // simd, simd).sum(axis=1)  # (row, lane)
        beats = np.maximum(per_slot.max(axis=1), 1).sum()
        fill[simd] = float(nz.sum() / (beats * simd))
    return dict(ok=bool(per_group.max() <= n), max_per_group=int(per_group.max()), density=float(nz.mean()), fill=fill)


def apply_(weight, n: int, m: int, stride: int, score=None):
    """Zero the masked weights of a torch parameter in place and return the mask."""
    mask = lane_nm_mask(weight, n, m, stride, score)
    weight.data.mul_(mask.to(weight.dtype))
    return mask


if __name__ == "__main__":  # self-test
    rng = np.random.default_rng(0)
    for shape, n, m, s in (((64, 576), 1, 4, 12), ((128, 64, 3, 3), 2, 4, 12), ((512, 512, 3, 3), 1, 8, 12),
                           ((256, 128, 1, 1), 1, 4, 8), ((192, 768), 1, 4, 8), ((96, 384), 2, 8, 48)):
        w = rng.standard_normal(shape)
        mask = lane_nm_mask(w, n, m, s)
        r = check_lane_nm(w * mask, n, m, s)
        assert mask.shape == w.shape and r["ok"] and abs(r["density"] - n / m) < 1e-9, (shape, r)
        assert all(abs(f - 1.0) < 1e-9 for f in r["fill"].values()), (shape, r["fill"])
        # the kept weights are the largest of their group
        g = np.abs(finn_matrix(w)).reshape(w.shape[0], -1, m, s)
        k = finn_matrix(mask).reshape(w.shape[0], -1, m, s)
        assert (np.where(k, g, np.inf).min(axis=2) >= np.where(k, -np.inf, g).max(axis=2)).all()
        # an unstructured mask of the same density is not balanced
        u = np.abs(w) >= np.quantile(np.abs(w), 1 - n / m)
        print(f"{str(shape):22s} {n}:{m} stride {s:2d}: density {r['density']:.3f}, fill {min(r['fill'].values()):.2f}"
              f"  (unstructured, same density: fill {min(check_lane_nm(w * u, m, m, s)['fill'].values()):.2f})")
    assert default_stride(576, 4, 3) == 12 and default_stride(64, 4, 3) == 8 and default_stride(192, 4, 4) == 8
    try:
        import torch

        for shape, n, m, s in (((128, 64, 3, 3), 1, 4, 12), ((192, 768), 2, 8, 8), ((64, 128, 1, 1), 1, 8, 8)):
            w = rng.standard_normal(shape)
            assert np.array_equal(lane_nm_mask(torch.from_numpy(w), n, m, s).numpy(), lane_nm_mask(w, n, m, s)), shape
        t = torch.nn.Conv2d(64, 128, 3, bias=False)
        mk = apply_(t.weight, 1, 4, 12)
        assert mk.dtype == torch.bool and mk.shape == t.weight.shape and check_lane_nm(t.weight, 1, 4, 12)["ok"]
        print("torch: ok")
    except ImportError:
        print("torch not installed, skipped")
    print("self-test passed")

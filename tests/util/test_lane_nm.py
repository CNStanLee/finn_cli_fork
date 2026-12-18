"""Tests for the lane-aligned N:M masks and their report on the MVAUs of a model."""

import pytest

import numpy as np

from finn.util.lane_nm import (
    apply_lane_nm_,
    check_lane_nm,
    default_stride,
    find_lane_nm,
    finn_matrix,
    from_finn_matrix,
    lane_nm_mask,
    slot_fill,
)
from finn.util.sfcsr import sfcsr_group_beats

# (weight shape, N, M, stride): linear and convolution weights
CASES = [
    ((32, 64), 1, 4, 8),
    ((32, 64), 2, 4, 16),
    ((16, 48), 1, 2, 12),
    ((8, 16, 3, 3), 1, 4, 12),
    ((8, 32, 1, 1), 2, 8, 4),
]


def random_weights(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    """Return random weights without zeros, so that a mask decides every zero."""
    rng = np.random.default_rng(seed)
    return (rng.integers(1, 8, size=shape) * rng.choice([-1, 1], size=shape)).astype(np.float32)


@pytest.mark.util
def test_finn_matrix_follows_the_input_order_of_finn() -> None:
    out, cin, kh, kw = 4, 3, 2, 2
    weight = np.arange(out * cin * kh * kw).reshape(out, cin, kh, kw)
    matrix = finn_matrix(weight)
    for o, c, y, x in np.ndindex(out, cin, kh, kw):
        assert matrix[o, (y * kw + x) * cin + c] == weight[o, c, y, x]
    assert np.array_equal(from_finn_matrix(matrix, weight.shape), weight)
    linear = np.arange(12).reshape(3, 4)
    assert np.array_equal(finn_matrix(linear), linear)
    with pytest.raises(ValueError):
        finn_matrix(np.zeros((2, 3, 4)))


@pytest.mark.util
@pytest.mark.parametrize("shape,n,m,stride", CASES)
def test_lane_nm_mask_keeps_n_of_every_group(
    shape: tuple[int, ...], n: int, m: int, stride: int
) -> None:
    weight = random_weights(shape)
    mask = lane_nm_mask(weight, n, m, stride)
    assert mask.shape == weight.shape and mask.dtype == bool
    kept = finn_matrix(mask)
    rows, cols = kept.shape
    # every group of M input words of a lane keeps exactly N
    per_group = kept.reshape(rows, cols // stride // m, m, stride).sum(axis=2)
    assert np.all(per_group == n)
    # and keeps the N largest magnitudes of its group
    magnitude = np.abs(finn_matrix(weight)).reshape(rows, cols // stride // m, m, stride)
    groups = kept.reshape(rows, cols // stride // m, m, stride)
    assert np.all(
        np.where(groups, magnitude, np.inf).min(axis=2)
        >= np.where(groups, -np.inf, magnitude).max(axis=2)
    )


@pytest.mark.util
@pytest.mark.parametrize("shape,n,m,stride", CASES)
def test_masked_weights_fill_every_slot(
    shape: tuple[int, ...], n: int, m: int, stride: int
) -> None:
    weight = random_weights(shape) * lane_nm_mask(random_weights(shape, 1), n, m, stride)
    check = check_lane_nm(weight, n, m, stride)
    assert check["ok"] and check["max_per_group"] == n
    assert check["density"] == pytest.approx(n / m)
    # every SIMD that divides the stride gives every slot the same number of weights
    assert set(check["fill"]) == {d for d in range(1, stride + 1) if stride % d == 0}
    assert all(fill == pytest.approx(1.0) for fill in check["fill"].values())
    # a finer pattern than the one applied does not hold
    if n > 1:
        assert not check_lane_nm(weight, n - 1, m, stride)["ok"]


@pytest.mark.util
def test_unstructured_sparsity_leaves_slots_idle() -> None:
    rng = np.random.default_rng(3)
    weight = random_weights((32, 64)) * (rng.random((32, 64)) < 0.25)
    check = check_lane_nm(weight, 1, 4, 8)
    assert not check["ok"] and check["max_per_group"] > 1
    assert check["fill"][8] < 0.8


@pytest.mark.util
@pytest.mark.parametrize("pe,simd", [(1, 1), (1, 8), (4, 8), (32, 64)])
def test_slot_fill_matches_the_beats_of_the_sparse_mvu(pe: int, simd: int) -> None:
    rng = np.random.default_rng(4)
    nonzero = rng.random((32, 64)) < 0.3
    beats = int(sfcsr_group_beats(nonzero.astype(np.float32), pe, simd).sum())
    assert slot_fill(nonzero, simd, pe) == pytest.approx(nonzero.sum() / (beats * pe * simd))
    assert slot_fill(np.ones((32, 64), dtype=bool), simd, pe) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        slot_fill(nonzero, 7, pe)


@pytest.mark.util
def test_default_stride_respects_the_weight_word() -> None:
    # 4 bit weights: SIMD <= 9, and the 64 / SIMD input words split into groups of 4
    assert default_stride(64, 4, 4) == 8
    # 2 bit weights: SIMD <= 18
    assert default_stride(64, 4, 2) == 16
    assert default_stride(36, 4, 4) == 9
    assert default_stride(6, 4, 4) is None


@pytest.mark.util
def test_mask_rejects_bad_patterns() -> None:
    weight = random_weights((8, 64))
    with pytest.raises(ValueError):
        lane_nm_mask(weight, 1, 4, 7)  # the stride does not divide the inputs
    with pytest.raises(ValueError):
        lane_nm_mask(weight, 1, 4, 32)  # 2 input words per lane, not a group of 4
    with pytest.raises(ValueError):
        lane_nm_mask(weight, 5, 4, 8)


@pytest.mark.util
@pytest.mark.parametrize("shape,n,m,stride", CASES)
def test_torch_mask_matches_numpy(shape: tuple[int, ...], n: int, m: int, stride: int) -> None:
    torch = pytest.importorskip("torch")
    # distinct magnitudes, so that the choice within a group is unique
    rng = np.random.default_rng(5)
    values = rng.permutation(np.prod(shape)).reshape(shape).astype(np.float32) + 1
    weight = values * rng.choice([-1, 1], size=shape)
    expected = lane_nm_mask(weight, n, m, stride)
    parameter = torch.nn.Parameter(torch.from_numpy(weight.copy()))
    mask = apply_lane_nm_(parameter, n, m, stride)
    assert isinstance(mask, torch.Tensor) and mask.dtype == torch.bool
    assert np.array_equal(mask.numpy(), expected)
    assert np.array_equal(parameter.detach().numpy(), weight * expected)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("impl", ["hls", "rtl"])
def test_lane_nm_report_finds_the_pattern_at_the_folding(impl: str) -> None:
    from finn.analysis.fpgadataflow.lane_nm_report import lane_nm_report
    from tests.fpgadataflow.test_specialize_sparse_mvau import MH, MW, PE, SIMD, make_layer

    # FINN keeps MVAU weights as (MW, MH): one column per output
    weights = random_weights((MH, MW))
    nm = (weights * lane_nm_mask(weights, 1, 4, SIMD)).T
    entry = next(iter(make_layer(nm, impl).analysis(lane_nm_report).values()))
    assert (entry["rows"], entry["cols"], entry["PE"], entry["SIMD"]) == (MH, MW, PE, SIMD)
    assert entry["pattern"] == "1:4" and entry["density"] == pytest.approx(0.25)
    assert entry["fill"] == pytest.approx(1.0)
    assert entry["op_type"] == f"MVAU_{impl}" and entry["weight_format"] == "dense"

    rng = np.random.default_rng(6)
    unstructured = weights.T * (rng.random((MW, MH)) < 0.25)
    entry = next(iter(make_layer(unstructured, impl).analysis(lane_nm_report).values()))
    assert entry["pattern"] != "1:4" and entry["fill"] < 0.8


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("enable", [True, False])
def test_build_writes_the_report_with_enable_sparse_mvau(enable: bool) -> None:
    import json
    from pathlib import Path

    from finn.builder.build_dataflow_config import DataflowBuildConfig, DataflowOutputType
    from finn.builder.build_dataflow_steps import (
        step_apply_folding_config,
        step_generate_estimate_reports,
    )
    from finn.util.basic import make_build_dir, robust_rmtree
    from tests.fpgadataflow.test_specialize_sparse_mvau import MH, PART, PE, SIMD, make_layer

    weights = random_weights((MH, 64))
    model = make_layer((weights * lane_nm_mask(weights, 1, 4, SIMD)).T, pe=1, simd=1)
    name = model.graph.node[0].name
    build_dir = Path(make_build_dir("test_lane_nm_report_"))
    try:
        folding_config_file = build_dir / "folding_config.json"
        folding_config_file.write_text(json.dumps({"Defaults": {}, name: {"PE": PE, "SIMD": SIMD}}))
        cfg = DataflowBuildConfig(
            output_dir=str(build_dir / "output"),
            synth_clk_period_ns=5.0,
            fpga_part=PART,
            generate_outputs=[DataflowOutputType.ESTIMATE_REPORTS],
            folding_config_file=folding_config_file,
            enable_sparse_mvau=enable,
        )
        model = step_apply_folding_config(model, cfg)
        step_generate_estimate_reports(model, cfg)
        report_file = cfg.get_report_directory() / "lane_nm_report.json"
        assert report_file.exists() == enable
        if enable:
            entry = json.loads(report_file.read_text())[model.graph.node[0].name]
            assert entry["weight_format"] == "sfcsr" and entry["pattern"] == "1:4"
            assert entry["fill"] == pytest.approx(1.0)
    finally:
        robust_rmtree(build_dir)


@pytest.mark.util
@pytest.mark.parametrize("shape, n, m, stride", CASES)
def test_find_lane_nm_finds_the_pattern_of_a_mask(
    shape: tuple[int, ...], n: int, m: int, stride: int
) -> None:
    """The finest pattern of masked weights is the one of the mask: never more weights per
    group, at the stride of the mask unless a coarser stride holds the same."""
    weight = random_weights(shape) * lane_nm_mask(random_weights(shape, 1), n, m, stride)
    cols = finn_matrix(weight).shape[1]
    strides = [s for s in range(1, cols + 1) if cols % s == 0]
    found = find_lane_nm(weight, strides)
    assert found is not None
    n_found, m_found, stride_found = found
    assert n_found / m_found <= n / m
    assert check_lane_nm(weight, n_found, m_found, stride_found)["ok"]
    if (n_found, m_found) == (n, m):
        assert stride_found >= stride


@pytest.mark.util
def test_find_lane_nm_prefers_the_pruned_pattern_over_coarser_ones() -> None:
    """1:4 weights at stride 2 also hold 2:8 at stride 2, two groups of a lane at a time: the
    1:4 is found."""
    weight = random_weights((16, 64)) * lane_nm_mask(random_weights((16, 64), 1), 1, 4, 2)
    assert check_lane_nm(weight, 2, 8, 2)["ok"]
    assert find_lane_nm(weight, [1, 2, 4, 8]) == (1, 4, 2)
    # among strides that miss it, none holds 1:4
    found = find_lane_nm(weight, [1, 4])
    assert found is None or found[0] / found[1] > 0.25 or found[1] > 4


@pytest.mark.util
def test_find_lane_nm_of_dense_weights_is_none() -> None:
    assert find_lane_nm(random_weights((8, 48)), [1, 2, 3, 4, 6, 12]) is None

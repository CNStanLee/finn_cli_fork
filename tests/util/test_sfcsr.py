"""Tests for the SF-CSR form of the weights of a folded matrix-vector layer."""

import pytest

import numpy as np

from finn.util.exception import FINNInternalError
from finn.util.sfcsr import (
    SFCSRWeights,
    decode_sfcsr,
    encode_sfcsr,
    sfcsr_group_beats,
    sfcsr_matvec,
    sfcsr_word_width,
    sfidx_width,
)

# 4 outputs and 4 inputs. With PE=2 and SIMD=2 the input words are the columns (0, 1) and
# (2, 3), and the row groups are the rows (0, 1) and (2, 3).
MATRIX = np.array(
    [
        [0, 0, 1, 0],
        [0, 0, 0, 0],
        [2, 0, 0, 3],
        [0, 0, 0, 4],
    ],
    dtype=np.float32,
)

# (rows, cols, PE, SIMD) of the randomized tests: unfolded, partially and fully folded
FOLDINGS = [
    (8, 12, 1, 1),
    (8, 12, 2, 3),
    (8, 12, 4, 4),
    (8, 12, 8, 12),
    (8, 12, 1, 12),
    (8, 12, 8, 1),
    (16, 9, 4, 3),
    (5, 7, 5, 1),
    (6, 64, 2, 8),
]
DENSITIES = [0.0, 0.05, 0.3, 1.0]


def random_matrix(rng: np.random.Generator, rows: int, cols: int, density: float) -> np.ndarray:
    """Return an integer matrix whose entries are nonzero with probability ``density``."""
    values = rng.integers(1, 8, size=(rows, cols)) * rng.choice([-1, 1], size=(rows, cols))
    return values * (rng.random((rows, cols)) < density)


def naive_group_beats(matrix: np.ndarray, pe: int, simd: int) -> list[int]:
    """Count the beats of each row group with plain loops as a reference."""
    rows, cols = matrix.shape
    beats = []
    for group in range(rows // pe):
        fullest = 0
        for row in range(group * pe, (group + 1) * pe):
            for lane in range(simd):
                nonzeros = sum(1 for col in range(lane, cols, simd) if matrix[row, col] != 0)
                fullest = max(fullest, nonzeros)
        beats.append(max(fullest, 1))
    return beats


@pytest.mark.util
@pytest.mark.parametrize(
    "num_input_words, width",
    [(1, 1), (2, 1), (3, 2), (4, 2), (5, 3), (8, 3), (9, 4), (1024, 10), (1025, 11)],
)
def test_sfidx_width(num_input_words: int, width: int) -> None:
    """An index of ceil(log2(n)) bits selects one of n input words, with at least one bit."""
    assert sfidx_width(num_input_words) == width


@pytest.mark.util
def test_sfcsr_word_width() -> None:
    """A beat holds a weight and an index per slot, and the last flag."""
    assert sfcsr_word_width(pe=1, simd=1, num_input_words=1, weight_bits=1) == 3
    assert sfcsr_word_width(pe=4, simd=8, num_input_words=8, weight_bits=4) == 4 * 8 * 7 + 1
    weights = encode_sfcsr(MATRIX, 2, 2)
    assert weights.word_width(weight_bits=3) == 2 * 2 * (3 + 1) + 1


@pytest.mark.util
def test_encode_sfcsr_small_matrix() -> None:
    """The SF-CSR form of a small matrix matches the form derived by hand."""
    weights = encode_sfcsr(MATRIX, 2, 2)
    # row group 0: only row 0 has a weight, in column 2: lane 0 of input word 1
    # row group 1: row 2 has column 0 (lane 0, word 0) and column 3 (lane 1, word 1),
    #              row 3 has column 3 (lane 1, word 1)
    assert weights.sfidx.tolist() == [[[1, 0], [0, 0]], [[0, 1], [0, 1]]]
    assert weights.val.tolist() == [[[1, 0], [0, 0]], [[2, 3], [0, 4]]]
    assert weights.last.tolist() == [True, True]
    assert weights.num_input_words == 2
    assert (weights.beats, weights.pe, weights.simd) == (2, 2, 2)
    assert (weights.groups, weights.rows, weights.cols) == (2, 4, 4)
    assert weights.group_beats.tolist() == [1, 1]
    assert weights.group_of_beat.tolist() == [0, 1]


@pytest.mark.util
def test_encode_sfcsr_slot_with_several_weights() -> None:
    """A slot with several weights spreads them over the beats in the order of the columns."""
    # lane 0 holds the columns 0, 2 and 4, lane 1 the columns 1, 3 and 5
    weights = encode_sfcsr(np.array([[5, 0, 6, 7, 0, 0]]), 1, 2)
    assert weights.sfidx.tolist() == [[[0, 1]], [[1, 0]]]
    assert weights.val.tolist() == [[[5, 7]], [[6, 0]]]
    assert weights.last.tolist() == [False, True]
    assert weights.group_beats.tolist() == [2]
    assert weights.group_of_beat.tolist() == [0, 0]


@pytest.mark.util
def test_encode_sfcsr_empty_row_group_takes_one_beat() -> None:
    """A row group without weights still takes a beat, so that it has a last beat."""
    matrix = np.zeros((4, 6), dtype=np.int8)
    matrix[3, 5] = -3
    weights = encode_sfcsr(matrix, 2, 3)
    assert weights.group_beats.tolist() == [1, 1]
    assert weights.last.tolist() == [True, True]
    assert not weights.val[0].any()
    assert not weights.sfidx[0].any()
    assert np.array_equal(decode_sfcsr(weights), matrix)
    all_zero = encode_sfcsr(np.zeros((4, 6)), 1, 2)
    assert all_zero.beats == all_zero.groups == 4
    assert not all_zero.val.any()


@pytest.mark.util
def test_encode_sfcsr_keeps_the_weight_data_type() -> None:
    """The weights keep their data type, the indices are integers."""
    weights = encode_sfcsr(MATRIX.astype(np.int8), 2, 2)
    assert weights.val.dtype == np.int8
    assert np.issubdtype(weights.sfidx.dtype, np.integer)
    assert weights.last.dtype == bool
    assert decode_sfcsr(weights).dtype == np.int8
    assert encode_sfcsr(MATRIX, 2, 2).val.dtype == np.float32


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd", FOLDINGS)
@pytest.mark.parametrize("density", DENSITIES)
def test_sfcsr_round_trip(
    rows: int, cols: int, pe: int, simd: int, density: float, finn_test_seed: int
) -> None:
    """Decoding the SF-CSR form of a matrix returns the matrix."""
    matrix = random_matrix(np.random.default_rng(finn_test_seed), rows, cols, density)
    weights = encode_sfcsr(matrix, pe, simd)
    assert (weights.rows, weights.cols, weights.pe, weights.simd) == (rows, cols, pe, simd)
    assert np.array_equal(decode_sfcsr(weights), matrix)


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd", FOLDINGS)
@pytest.mark.parametrize("density", DENSITIES)
def test_sfcsr_matvec_matches_dense_product(
    rows: int, cols: int, pe: int, simd: int, density: float, finn_test_seed: int
) -> None:
    """Following the beats computes the same as the dense matrix-vector product."""
    rng = np.random.default_rng(finn_test_seed)
    matrix = random_matrix(rng, rows, cols, density)
    vector = rng.integers(-8, 8, size=cols)
    result = sfcsr_matvec(encode_sfcsr(matrix, pe, simd), vector)
    assert result.shape == (rows,)
    assert np.array_equal(result, matrix @ vector)


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd", FOLDINGS)
@pytest.mark.parametrize("density", DENSITIES)
def test_sfcsr_structure(
    rows: int, cols: int, pe: int, simd: int, density: float, finn_test_seed: int
) -> None:
    """The beats, indices and padding of the SF-CSR form follow its definition."""
    matrix = random_matrix(np.random.default_rng(finn_test_seed), rows, cols, density)
    weights = encode_sfcsr(matrix, pe, simd)
    group_beats = naive_group_beats(matrix, pe, simd)
    assert sfcsr_group_beats(matrix, pe, simd).tolist() == group_beats
    assert weights.group_beats.tolist() == group_beats
    assert weights.beats == sum(group_beats)
    assert weights.groups == rows // pe
    assert weights.last[-1]
    # every weight is stored exactly once, and all other slots are padding
    assert np.count_nonzero(weights.val) == np.count_nonzero(matrix)
    assert weights.sfidx.min() >= 0
    assert weights.sfidx.max() < weights.num_input_words
    assert not weights.sfidx[weights.val == 0].any()
    # a slot never needs more beats than the dense schedule has steps per row group
    assert max(group_beats) <= cols // simd
    for group in range(weights.groups):
        beats_of_group = np.flatnonzero(weights.group_of_beat == group)
        for row in range(pe):
            for lane in range(simd):
                used = weights.val[beats_of_group, row, lane] != 0
                # the weights of a slot fill the first beats of its row group ...
                assert used[: np.count_nonzero(used)].all()
                # ... in the order of their columns
                words = weights.sfidx[beats_of_group, row, lane][used]
                assert (np.diff(words) > 0).all()


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd", FOLDINGS)
def test_sfcsr_of_dense_matrix_takes_as_many_beats_as_the_dense_schedule(
    rows: int, cols: int, pe: int, simd: int
) -> None:
    """Without zeros every slot processes every input word."""
    weights = encode_sfcsr(np.ones((rows, cols)), pe, simd)
    assert weights.beats == (rows // pe) * (cols // simd)
    assert set(weights.group_beats.tolist()) == {cols // simd}


@pytest.mark.util
def test_sfcsr_beats_depend_on_the_fullest_slot() -> None:
    """A single row with many weights in one lane sets the beats of its whole row group."""
    matrix = np.zeros((4, 16))
    matrix[1, 0::4] = 1  # four weights, all in lane 0 for SIMD=4
    assert sfcsr_group_beats(matrix, 2, 4).tolist() == [4, 1]
    assert sfcsr_group_beats(matrix, 4, 4).tolist() == [4]
    matrix = np.zeros((4, 16))
    matrix[1, 0:4] = 1  # four weights, one per lane
    assert sfcsr_group_beats(matrix, 2, 4).tolist() == [1, 1]


@pytest.mark.util
@pytest.mark.parametrize("pe, simd", [(3, 2), (2, 3), (0, 2), (2, 0), (-1, 1)])
def test_sfcsr_rejects_foldings_that_do_not_divide_the_matrix(pe: int, simd: int) -> None:
    """PE has to divide the rows and SIMD the columns."""
    with pytest.raises(FINNInternalError, match="SF-CSR needs PE to divide"):
        encode_sfcsr(MATRIX, pe, simd)
    with pytest.raises(FINNInternalError, match="SF-CSR needs PE to divide"):
        sfcsr_group_beats(MATRIX, pe, simd)


@pytest.mark.util
def test_sfcsr_rejects_wrong_shapes() -> None:
    """Only matrices can be encoded, and an input has to match the columns."""
    with pytest.raises(FINNInternalError, match="needs a weight matrix"):
        encode_sfcsr(np.zeros((2, 2, 2)), 1, 1)
    with pytest.raises(FINNInternalError, match="applied to an input of shape"):
        sfcsr_matvec(encode_sfcsr(MATRIX, 2, 2), np.zeros(5))


@pytest.mark.util
def test_sfcsr_of_matrix_without_rows() -> None:
    """A matrix without rows has no row groups and no beats."""
    weights = encode_sfcsr(np.zeros((0, 4)), 1, 2)
    assert (weights.beats, weights.groups, weights.rows, weights.cols) == (0, 0, 0, 4)
    assert sfcsr_group_beats(np.zeros((0, 4)), 1, 2).tolist() == []
    assert decode_sfcsr(weights).shape == (0, 4)
    assert sfcsr_matvec(weights, np.ones(4)).shape == (0,)


@pytest.mark.util
def test_sfcsr_weights_are_immutable_records() -> None:
    """The fields of the SF-CSR form cannot be reassigned."""
    weights = encode_sfcsr(MATRIX, 2, 2)
    assert isinstance(weights, SFCSRWeights)
    with pytest.raises(AttributeError):
        weights.num_input_words = 3  # type: ignore[misc]

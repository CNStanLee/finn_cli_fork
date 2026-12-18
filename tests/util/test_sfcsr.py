"""Tests for the SF-CSR form of the weights of a folded matrix-vector layer."""

import pytest

import itertools
import math
import numpy as np

from finn.util.exception import FINNInternalError
from finn.util.sfcsr import (
    SFCSRWeights,
    cheapest_sfcsr_folding,
    cheapest_sfcsr_window,
    decode_sfcsr,
    encode_sfcsr,
    lane_block_order,
    out_word_width,
    pack_sfcsr_beats,
    pack_sfcsr_out_words,
    sfcsr_group_beats,
    sfcsr_matvec,
    sfcsr_row_groups,
    sfcsr_window_beats,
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


def unpack_beat(word: int, pe: int, simd: int, weight_bits: int, index_bits: int) -> tuple:
    """Take a word of a weight stream apart with plain bit operations as a reference.

    Returns the weights and indices as lists over the slots, with the weights read as
    signed numbers, and the last flag.
    """
    slots = pe * simd
    vals, idxs = [], []
    for slot in range(slots):
        raw = (word >> (slot * weight_bits)) & ((1 << weight_bits) - 1)
        vals.append(raw - (1 << weight_bits) if raw >> (weight_bits - 1) else raw)
        idxs.append((word >> (slots * weight_bits + slot * index_bits)) & ((1 << index_bits) - 1))
    last_bit = slots * (weight_bits + index_bits)
    assert word >> (last_bit + 1) == 0, "bits beyond the last flag"
    return vals, idxs, bool((word >> last_bit) & 1)


@pytest.mark.util
def test_pack_sfcsr_beats_small_matrix() -> None:
    """The words of a small matrix match the bits written down by hand."""
    matrix = MATRIX.copy()
    matrix[2, 3] = -3
    weights = encode_sfcsr(matrix, 2, 2)
    # 3 weight bits and 1 index bit per slot: weights in bits 0-11, indices in bits 12-15,
    # the last flag in bit 16
    assert pack_sfcsr_beats(weights, 3) == [
        # slot 0 holds the weight 1 of input word 1
        (1 << 16) | (1 << 12) | 0b001,
        # slot 0: weight 2 of word 0, slot 1: weight -3 of word 1, slot 3: weight 4 of word 1
        (1 << 16) | (1 << 15) | (1 << 13) | (0b100 << 9) | (0b101 << 3) | 0b010,
    ]


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd", FOLDINGS)
@pytest.mark.parametrize("density", DENSITIES)
def test_pack_sfcsr_beats_layout(
    rows: int, cols: int, pe: int, simd: int, density: float, finn_test_seed: int
) -> None:
    """Every word holds the weights, the indices and the last flag of its beat."""
    matrix = random_matrix(np.random.default_rng(finn_test_seed), rows, cols, density)
    weights = encode_sfcsr(matrix, pe, simd)
    weight_bits = 4  # the weights of random_matrix lie between -7 and 7
    index_bits = sfidx_width(weights.num_input_words)
    words = pack_sfcsr_beats(weights, weight_bits)
    assert len(words) == weights.beats
    assert all(type(word) is int for word in words)
    assert max(words).bit_length() <= weights.word_width(weight_bits)
    for beat, word in enumerate(words):
        vals, idxs, last = unpack_beat(word, pe, simd, weight_bits, index_bits)
        assert vals == weights.val[beat].reshape(-1).tolist()
        assert idxs == weights.sfidx[beat].reshape(-1).tolist()
        assert last == weights.last[beat]


@pytest.mark.util
def test_pack_sfcsr_beats_accepts_integer_valued_floats_and_unsigned_weights() -> None:
    """Weights stored as floats are packed like integers, unsigned ones use all bits."""
    as_float = pack_sfcsr_beats(encode_sfcsr(MATRIX, 2, 2), 4)
    as_int = pack_sfcsr_beats(encode_sfcsr(MATRIX.astype(np.int64), 2, 2), 4)
    assert as_float == as_int
    unsigned = encode_sfcsr(np.array([[15, 0], [0, 8]]), 1, 1)
    assert [word & 0xF for word in pack_sfcsr_beats(unsigned, 4)] == [15, 8]


@pytest.mark.util
def test_pack_sfcsr_beats_rejects_weights_that_do_not_fit() -> None:
    """Fractional weights and weights beyond the weight bits cannot be packed."""
    with pytest.raises(FINNInternalError, match="have to be integers"):
        pack_sfcsr_beats(encode_sfcsr(np.array([[0.5, 0.0]]), 1, 1), 4)
    with pytest.raises(FINNInternalError, match="do not fit into 3 bits"):
        pack_sfcsr_beats(encode_sfcsr(np.array([[8, 0]]), 1, 1), 3)
    with pytest.raises(FINNInternalError, match="do not fit into 3 bits"):
        pack_sfcsr_beats(encode_sfcsr(np.array([[-5, 0]]), 1, 1), 3)


@pytest.mark.util
def test_pack_sfcsr_beats_of_matrix_without_rows() -> None:
    """A matrix without rows has no words."""
    assert pack_sfcsr_beats(encode_sfcsr(np.zeros((0, 4)), 1, 2), 4) == []


def brute_force_cheapest_folding(
    matrix: np.ndarray, max_cycles: int, max_simd: int | None
) -> tuple[int, int, int] | None:
    """Judge every folding of a matrix one by one as a reference."""
    rows, cols = matrix.shape
    best = None
    for pe in range(1, rows + 1):
        for simd in range(1, cols + 1):
            if rows % pe or cols % simd or (max_simd is not None and simd > max_simd):
                continue
            beats = sum(naive_group_beats(matrix, pe, simd))
            cycles = max(cols // simd, beats)
            if cycles <= max_cycles:
                key = (pe * simd, cycles, simd)
                if best is None or key < best[0]:
                    best = (key, (pe, simd, beats))
    return None if best is None else best[1]


@pytest.mark.util
@pytest.mark.parametrize("rows, cols", [(8, 12), (16, 9), (6, 64), (5, 7), (12, 12)])
@pytest.mark.parametrize("density", [0.0, 0.05, 0.3, 1.0])
def test_cheapest_sfcsr_folding_matches_brute_force(
    rows: int, cols: int, density: float, finn_test_seed: int
) -> None:
    """For every cycle limit the search returns the folding a full enumeration finds."""
    matrix = random_matrix(np.random.default_rng(finn_test_seed), rows, cols, density)
    for max_simd in (None, 1, 4):
        for max_cycles in (1, 2, 3, 5, 8, 13, 30, rows * cols):
            expected = brute_force_cheapest_folding(matrix, max_cycles, max_simd)
            assert cheapest_sfcsr_folding(matrix, max_cycles, max_simd) == expected


@pytest.mark.util
@pytest.mark.parametrize("rows, cols", [(8, 12), (6, 64), (12, 12)])
@pytest.mark.parametrize("density", [0.05, 0.3])
def test_cheapest_sfcsr_folding_by_cost_matches_brute_force(
    rows: int, cols: int, density: float, finn_test_seed: int
) -> None:
    """A cost function replaces the number of slots as what the search minimizes, and a
    folding it returns infinity for is not used."""
    matrix = random_matrix(np.random.default_rng(finn_test_seed), rows, cols, density)

    def memory_bits(pe: int, simd: int, beats: int) -> float:
        """Return the bits of a weight memory of 4 bit weights, none for a single lane."""
        return math.inf if simd == 1 else beats * sfcsr_word_width(pe, simd, cols // simd, 4)

    for max_cycles in (3, 8, 30, rows * cols):
        candidates = []
        for pe in (d for d in range(1, rows + 1) if rows % d == 0):
            for simd in (d for d in range(2, cols + 1) if cols % d == 0):
                beats = sum(naive_group_beats(matrix, pe, simd))
                cycles = max(cols // simd, beats)
                if cycles <= max_cycles:
                    candidates.append(
                        (memory_bits(pe, simd, beats), pe * simd, cycles, simd, pe, beats)
                    )
        expected = None
        if candidates:
            _, _, _, simd, pe, beats = min(candidates)
            expected = (pe, simd, beats)
        assert cheapest_sfcsr_folding(matrix, max_cycles, cost=memory_bits) == expected


@pytest.mark.util
def test_cheapest_sfcsr_folding_cost_of_slots_is_the_default() -> None:
    """Without a cost function a folding costs its slots."""
    for max_cycles in (1, 2, 4, 5, 16):
        assert cheapest_sfcsr_folding(
            MATRIX, max_cycles, cost=lambda pe, simd, _beats: pe * simd
        ) == cheapest_sfcsr_folding(MATRIX, max_cycles)
    assert cheapest_sfcsr_folding(MATRIX, 16, cost=lambda *_: math.inf) is None
    # only foldings that stay within the cycles are judged
    judged = []
    cheapest_sfcsr_folding(MATRIX, 2, cost=lambda pe, simd, beats: judged.append(beats) or 1.0)
    assert judged and max(judged) <= 2


@pytest.mark.util
def test_cheapest_sfcsr_folding_small_matrix() -> None:
    """The fewer cycles are allowed, the more slots the cheapest folding needs."""
    # a single slot serves the four weights of the matrix one after the other, but it needs
    # a beat for each of the four rows and the four input words
    assert cheapest_sfcsr_folding(MATRIX, 16) == (1, 1, 5)
    assert cheapest_sfcsr_folding(MATRIX, 5) == (1, 1, 5)
    # two rows at a time: 3 beats, but still four input words
    assert cheapest_sfcsr_folding(MATRIX, 4) == (2, 1, 3)
    # two input words of two lanes: 2 beats
    assert cheapest_sfcsr_folding(MATRIX, 2) == (2, 2, 2)
    # a single cycle needs the whole matrix at once
    assert cheapest_sfcsr_folding(MATRIX, 1) == (4, 4, 1)
    assert cheapest_sfcsr_folding(MATRIX, 0) is None


@pytest.mark.util
def test_cheapest_sfcsr_folding_respects_max_simd() -> None:
    """Without wide input words the input words bound the cycles from below."""
    assert cheapest_sfcsr_folding(MATRIX, 1, max_simd=2) is None
    assert cheapest_sfcsr_folding(MATRIX, 2, max_simd=2) == (2, 2, 2)
    assert cheapest_sfcsr_folding(MATRIX, 2, max_simd=1) is None
    assert cheapest_sfcsr_folding(MATRIX, 4, max_simd=1) == (2, 1, 3)


@pytest.mark.util
def test_cheapest_sfcsr_folding_of_sparse_matrix_needs_few_slots() -> None:
    """A matrix with few weights reaches the cycles of a dense folding with fewer slots."""
    rng = np.random.default_rng(0)
    matrix = random_matrix(rng, 32, 64, 0.1)
    # the dense schedule takes 64 steps with 4 x 8 slots
    pe, simd, beats = cheapest_sfcsr_folding(matrix, 64)
    assert pe * simd < 32 / 2
    assert max(64 // simd, beats) <= 64
    assert beats == int(sfcsr_group_beats(matrix, pe, simd).sum())
    # a matrix without zeros needs all of them
    dense = np.ones((32, 64))
    pe, simd, beats = cheapest_sfcsr_folding(dense, 64)
    assert (pe * simd, beats) == (32, 64)


@pytest.mark.util
def test_cheapest_sfcsr_folding_rejects_wrong_shapes() -> None:
    """Only matrices can be folded."""
    with pytest.raises(FINNInternalError, match="needs a weight matrix"):
        cheapest_sfcsr_folding(np.zeros((2, 2, 2)), 4)


# ---------------------------------------------------------------------------
# Regrouped rows
# ---------------------------------------------------------------------------


def uneven_matrix(rng: np.random.Generator, rows: int, cols: int, density: float) -> np.ndarray:
    """Return an integer matrix whose rows differ a lot in their share of nonzero entries."""
    return random_matrix(rng, rows, cols, density) * (
        rng.random((rows, cols)) < rng.choice([0.15, 1.0], size=(rows, 1))
    )


def naive_row_beats(matrix: np.ndarray, row: int, simd: int) -> int:
    """Count the beats that a row needs by itself with plain loops."""
    return max(
        sum(1 for col in range(lane, matrix.shape[1], simd) if matrix[row, col] != 0)
        for lane in range(simd)
    )


REGROUP_SHAPES = [(8, 12, 2, 3), (12, 8, 4, 2), (6, 6, 3, 1), (16, 24, 4, 4), (10, 9, 5, 3)]


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd", REGROUP_SHAPES)
@pytest.mark.parametrize("density", [0.0, 0.2, 0.6, 1.0])
def test_sfcsr_row_groups_keep_positions_and_sort_by_beats(
    rows: int, cols: int, pe: int, simd: int, density: float, finn_test_seed: int
) -> None:
    """Every position has each of its rows in exactly one row group, in the order of the
    beats they need."""
    matrix = uneven_matrix(np.random.default_rng(finn_test_seed), rows, cols, density)
    out_word = sfcsr_row_groups(matrix, pe, simd)
    assert out_word.shape == (rows // pe, pe)
    for position in range(pe):
        assert sorted(out_word[:, position]) == list(range(rows // pe))
        needs = [
            naive_row_beats(matrix, word * pe + position, simd) for word in out_word[:, position]
        ]
        assert needs == sorted(needs, reverse=True)
    # the beats of a row group are those of its fullest row
    expected = [
        max(1, *(naive_row_beats(matrix, out_word[g, q] * pe + q, simd) for q in range(pe)))
        for g in range(rows // pe)
    ]
    assert sfcsr_group_beats(matrix, pe, simd, regroup=True).tolist() == expected


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd", REGROUP_SHAPES)
@pytest.mark.parametrize("density", [0.0, 0.2, 0.6, 1.0])
def test_regrouped_sfcsr_round_trip_and_matvec(
    rows: int, cols: int, pe: int, simd: int, density: float, finn_test_seed: int
) -> None:
    """Regrouped weights decode to the same matrix and compute the same product, in the
    order of the rows, in no more beats than without regrouping."""
    rng = np.random.default_rng(finn_test_seed)
    matrix = uneven_matrix(rng, rows, cols, density)
    plain = encode_sfcsr(matrix, pe, simd)
    regrouped = encode_sfcsr(matrix, pe, simd, regroup=True)
    assert plain.out_word is None
    assert np.array_equal(regrouped.out_word, sfcsr_row_groups(matrix, pe, simd))
    assert np.array_equal(decode_sfcsr(regrouped), matrix)
    vector = rng.integers(-8, 8, size=cols)
    assert np.array_equal(sfcsr_matvec(regrouped, vector), matrix @ vector)
    assert regrouped.beats == sfcsr_group_beats(matrix, pe, simd, regroup=True).sum()
    assert regrouped.beats <= plain.beats
    assert (regrouped.rows, regrouped.cols, regrouped.groups) == (rows, cols, rows // pe)
    # every row is computed at its own position
    assert np.array_equal(regrouped.row_of_slot % pe, np.tile(np.arange(pe), (rows // pe, 1)))
    assert sorted(regrouped.row_of_slot.reshape(-1)) == list(range(rows))
    assert np.array_equal(plain.row_of_slot.reshape(-1), np.arange(rows))


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd", [(6, 6, 2, 2), (8, 4, 2, 1), (6, 8, 3, 2)])
def test_regrouping_takes_the_fewest_beats(
    rows: int, cols: int, pe: int, simd: int, finn_test_seed: int
) -> None:
    """No other assignment of the rows of every position to the row groups takes fewer
    beats."""
    rng = np.random.default_rng(finn_test_seed)
    groups = rows // pe
    for density in (0.2, 0.5):
        matrix = uneven_matrix(rng, rows, cols, density)
        needs = [
            [naive_row_beats(matrix, g * pe + q, simd) for g in range(groups)] for q in range(pe)
        ]
        fewest = min(
            sum(max(1, *(needs[q][order[q][g]] for q in range(pe))) for g in range(groups))
            for order in itertools.product(itertools.permutations(range(groups)), repeat=pe)
        )
        assert sfcsr_group_beats(matrix, pe, simd, regroup=True).sum() == fewest


@pytest.mark.util
def test_regrouping_separates_full_and_empty_rows() -> None:
    """Two full and two empty rows at alternating positions: without regrouping every
    row group waits for a full row."""
    matrix = np.zeros((4, 6), dtype=np.int64)
    matrix[0] = matrix[3] = 1
    assert sfcsr_group_beats(matrix, 2, 1).tolist() == [6, 6]
    assert sfcsr_group_beats(matrix, 2, 1, regroup=True).tolist() == [6, 1]
    # position 0 keeps its order, position 1 takes row 3 first
    assert sfcsr_row_groups(matrix, 2, 1).tolist() == [[0, 1], [1, 0]]
    weights = encode_sfcsr(matrix, 2, 1, regroup=True)
    assert weights.row_of_slot.tolist() == [[0, 3], [2, 1]]
    assert np.array_equal(sfcsr_matvec(weights, np.arange(6)), [15, 0, 0, 15])


@pytest.mark.util
def test_pack_sfcsr_out_words() -> None:
    """The output words are packed row group by row group, position by position."""
    assert [out_word_width(groups) for groups in (1, 2, 3, 4, 5, 256, 257)] == [1, 1, 2, 2, 3, 8, 9]
    matrix = np.zeros((6, 4), dtype=np.int64)
    matrix[[1, 2, 4]] = 1  # the full rows 1 (position 1), 2 (position 0) and 4 (position 0)
    weights = encode_sfcsr(matrix, 2, 2, regroup=True)
    assert weights.out_word.tolist() == [[1, 0], [2, 1], [0, 2]]
    packed = pack_sfcsr_out_words(weights)
    fields = [(packed >> (2 * slot)) & 3 for slot in range(6)]
    assert fields == [1, 0, 2, 1, 0, 2]
    assert packed < 1 << 12
    # without regrouping row group g computes output word g at every position
    plain = pack_sfcsr_out_words(encode_sfcsr(matrix, 2, 2))
    assert [(plain >> (2 * slot)) & 3 for slot in range(6)] == [0, 0, 1, 1, 2, 2]


@pytest.mark.util
@pytest.mark.parametrize("rows, cols", [(8, 12), (16, 9), (12, 12)])
def test_cheapest_sfcsr_folding_with_regrouped_rows(
    rows: int, cols: int, finn_test_seed: int
) -> None:
    """With regrouped rows the search counts their beats, and never needs more slots."""
    matrix = uneven_matrix(np.random.default_rng(finn_test_seed), rows, cols, 0.3)
    for max_cycles in (3, 5, 8, 13, 30, rows * cols):
        best = None
        for pe in (d for d in range(1, rows + 1) if rows % d == 0):
            for simd in (d for d in range(1, cols + 1) if cols % d == 0):
                beats = int(sfcsr_group_beats(matrix, pe, simd, regroup=True).sum())
                cycles = max(cols // simd, beats)
                if cycles <= max_cycles:
                    key = (pe * simd, cycles, simd)
                    if best is None or key < best[0]:
                        best = (key, (pe, simd, beats))
        expected = None if best is None else best[1]
        regrouped = cheapest_sfcsr_folding(matrix, max_cycles, regroup=True)
        assert regrouped == expected
        plain = cheapest_sfcsr_folding(matrix, max_cycles)
        if plain is not None:
            assert regrouped[0] * regrouped[1] <= plain[0] * plain[1]


# Windows: the index of a weight is the place of its input word in a window

# (rows, cols, PE, SIMD, window) with windows that divide the cols / SIMD input words
WINDOWED_FOLDINGS = [
    (8, 12, 1, 1, 4),
    (8, 12, 2, 3, 2),
    (8, 12, 2, 3, 4),
    (8, 12, 8, 12, 1),
    (16, 9, 4, 3, 3),
    (6, 64, 2, 8, 4),
    (6, 64, 3, 2, 16),
    (6, 64, 1, 4, 1),
]

# (rows, cols, N, M, stride) of N:M masks along the lanes, see lane_mask
LANE_MASKS = [
    (8, 96, 1, 4, 12),
    (8, 96, 2, 4, 12),
    (6, 96, 1, 8, 12),
    (4, 64, 1, 4, 8),
    (4, 48, 3, 4, 6),
]


def lane_mask(rng: np.random.Generator, rows: int, cols: int, n: int, m: int, stride: int):
    """Return a matrix that keeps N nonzero weights in every group of M of the inputs
    ``l, l + stride, l + 2 * stride, ...`` of every row."""
    values = rng.integers(1, 8, size=(rows, cols)) * rng.choice([-1, 1], size=(rows, cols))
    score = rng.random((rows, cols // stride // m, m, stride))
    keep = score.argsort(axis=2).argsort(axis=2) < n
    return values * keep.reshape(rows, cols)


@pytest.mark.util
def test_sfcsr_word_width_with_windows() -> None:
    """With windows an index only selects among the input words of a window."""
    assert sfcsr_word_width(4, 8, 64, weight_bits=4, window=4) == 4 * 8 * (4 + 2) + 1
    assert sfcsr_word_width(4, 8, 64, weight_bits=4, window=1) == 4 * 8 * (4 + 1) + 1
    assert sfcsr_word_width(4, 8, 64, weight_bits=4, window=0) == 4 * 8 * (4 + 6) + 1


@pytest.mark.util
def test_encode_sfcsr_with_windows_small_matrix() -> None:
    """Every row group spends as many beats on a window as the fullest slot needs."""
    # PE=1, SIMD=2: 4 input words in windows of 2, lane 0 of row 0 has two weights in the
    # second window
    matrix = np.array([[1, 0, 0, 2, 3, 0, 4, 5], [0, 0, 0, 0, 0, 6, 0, 0]])
    weights = encode_sfcsr(matrix, 1, 2, window=2)
    assert weights.window == 2
    assert weights.window_beats == 2
    assert weights.beats == 2 * 2 * 2
    assert weights.last.tolist() == [False, False, False, True] * 2
    assert weights.val[:, 0].tolist() == [
        [1, 2],
        [0, 0],
        [3, 5],
        [4, 0],
        [0, 0],
        [0, 0],
        [0, 6],
        [0, 0],
    ]
    assert weights.sfidx[:, 0].tolist() == [
        [0, 1],
        [0, 0],
        [2, 3],
        [3, 2],
        [0, 0],
        [0, 0],
        [2, 2],
        [2, 2],
    ]
    assert weights.stored_sfidx[:, 0].tolist() == [
        [0, 1],
        [0, 0],
        [0, 1],
        [1, 0],
        [0, 0],
        [0, 0],
        [0, 0],
        [0, 0],
    ]
    assert np.array_equal(decode_sfcsr(weights), matrix)


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd, window", WINDOWED_FOLDINGS)
@pytest.mark.parametrize("density", DENSITIES)
@pytest.mark.parametrize("regroup", [False, True])
def test_sfcsr_with_windows_round_trip_and_product(
    rows: int,
    cols: int,
    pe: int,
    simd: int,
    window: int,
    density: float,
    regroup: bool,
    finn_test_seed: int,
) -> None:
    """Any matrix can be stored with windows, it only takes more beats if it is uneven."""
    rng = np.random.default_rng(finn_test_seed)
    matrix = random_matrix(rng, rows, cols, density)
    weights = encode_sfcsr(matrix, pe, simd, regroup, window)
    assert np.array_equal(decode_sfcsr(weights), matrix)
    vector = rng.integers(-8, 8, size=cols)
    assert np.array_equal(sfcsr_matvec(weights, vector), matrix @ vector)
    assert weights.beats == sfcsr_window_beats(matrix, pe, simd, window)
    assert weights.beats >= int(sfcsr_group_beats(matrix, pe, simd, regroup).sum())


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd, window", WINDOWED_FOLDINGS)
@pytest.mark.parametrize("density", DENSITIES)
def test_sfcsr_with_windows_structure(
    rows: int, cols: int, pe: int, simd: int, window: int, density: float, finn_test_seed: int
) -> None:
    """Every row group takes the same beats for every window, and every slot reads an
    input word of the window of its beat."""
    matrix = random_matrix(np.random.default_rng(finn_test_seed), rows, cols, density)
    weights = encode_sfcsr(matrix, pe, simd, window=window)
    input_words = cols // simd
    slots = (matrix != 0).reshape(rows // pe, pe, input_words // window, window, simd)
    per_window = max(int(slots.sum(axis=3).max(initial=0)), 1)
    assert weights.window_beats == per_window
    assert weights.groups == rows // pe
    assert (weights.group_beats == (input_words // window) * per_window).all()
    beat_of_group = np.arange(weights.beats) % ((input_words // window) * per_window)
    window_of_beat = (beat_of_group // per_window).reshape(-1, 1, 1)
    assert (weights.sfidx // window == window_of_beat).all()
    assert (weights.stored_sfidx < window).all()
    assert np.count_nonzero(weights.val) == np.count_nonzero(matrix)


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd, window", WINDOWED_FOLDINGS)
@pytest.mark.parametrize("density", DENSITIES)
def test_pack_sfcsr_beats_layout_with_windows(
    rows: int, cols: int, pe: int, simd: int, window: int, density: float, finn_test_seed: int
) -> None:
    """A word holds the place of every input word in its window in the bits of a window."""
    matrix = random_matrix(np.random.default_rng(finn_test_seed), rows, cols, density)
    weights = encode_sfcsr(matrix, pe, simd, window=window)
    weight_bits = 4
    index_bits = sfidx_width(window)
    words = pack_sfcsr_beats(weights, weight_bits)
    assert len(words) == weights.beats
    assert weights.word_width(weight_bits) == pe * simd * (weight_bits + index_bits) + 1
    assert max(words, default=0).bit_length() <= weights.word_width(weight_bits)
    for beat, word in enumerate(words):
        vals, idxs, last = unpack_beat(word, pe, simd, weight_bits, index_bits)
        assert vals == weights.val[beat].reshape(-1).tolist()
        assert idxs == (weights.sfidx[beat] % window).reshape(-1).tolist()
        assert last == weights.last[beat]


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, n, m, stride", LANE_MASKS)
def test_cheapest_sfcsr_window_of_lane_mask(
    rows: int, cols: int, n: int, m: int, stride: int, finn_test_seed: int
) -> None:
    """N:M sparsity along the lanes takes windows of M * stride / SIMD input words for
    every SIMD that divides the stride, without a single padded slot."""
    matrix = lane_mask(np.random.default_rng(finn_test_seed), rows, cols, n, m, stride)
    for simd in (d for d in range(1, stride + 1) if stride % d == 0):
        for pe in (d for d in range(1, rows + 1) if rows % d == 0):
            window = cheapest_sfcsr_window(matrix, pe, simd)
            input_words = cols // simd
            expected = m * stride // simd
            if sfidx_width(expected) < sfidx_width(input_words):
                assert window == expected
            else:
                assert window == 0
                continue
            weights = encode_sfcsr(matrix, pe, simd, window=window)
            assert weights.window_beats == n * stride // simd
            assert weights.beats * pe * simd == np.count_nonzero(matrix)
            assert np.count_nonzero(weights.val) == weights.val.size
            assert np.array_equal(decode_sfcsr(weights), matrix)


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd", FOLDINGS)
@pytest.mark.parametrize("density", DENSITIES)
@pytest.mark.parametrize("regroup", [False, True])
def test_cheapest_sfcsr_window_matches_brute_force(
    rows: int, cols: int, pe: int, simd: int, density: float, regroup: bool, finn_test_seed: int
) -> None:
    """The window is the smallest one with shorter indices that takes no more beats."""
    matrix = random_matrix(np.random.default_rng(finn_test_seed), rows, cols, density)
    input_words = cols // simd
    beats = int(sfcsr_group_beats(matrix, pe, simd, regroup).sum())
    expected = 0
    for window in range(1, input_words + 1):
        if input_words % window or sfidx_width(window) >= sfidx_width(input_words):
            continue
        if sfcsr_window_beats(matrix, pe, simd, window) <= beats:
            expected = window
            break
    assert cheapest_sfcsr_window(matrix, pe, simd, regroup) == expected


@pytest.mark.util
def test_cheapest_sfcsr_window_of_dense_and_uneven_matrices() -> None:
    """A dense matrix has one weight per slot and input word, an uneven one no window."""
    assert cheapest_sfcsr_window(np.ones((4, 32)), 2, 4) == 1
    uneven = np.zeros((4, 32))
    uneven[0, :16] = 1
    assert cheapest_sfcsr_window(uneven, 2, 4) == 0


@pytest.mark.util
@pytest.mark.parametrize("window", [3, 5, 7, -1])
def test_sfcsr_rejects_windows_that_do_not_divide_the_input_words(window: int) -> None:
    """The input words have to split into whole windows."""
    with pytest.raises(FINNInternalError, match="window"):
        encode_sfcsr(np.ones((4, 16)), 2, 2, window=window)
    with pytest.raises(FINNInternalError, match="window"):
        sfcsr_window_beats(np.ones((4, 16)), 2, 2, window)


def underfull_lane_mask(rng: np.random.Generator, rows: int, cols: int, stride: int):
    """Return a 1:4 mask along the lanes of which some groups have lost their weight, as
    quantization leaves it: no slot is full in every window."""
    matrix = lane_mask(rng, rows, cols, 1, 4, stride)
    kept = matrix.reshape(rows, cols // stride // 4, 4, stride)
    groups = kept.shape[1]
    for row in range(rows):
        for lane in range(stride):
            kept[row, (row + lane) % groups, :, lane] = 0  # one group of every lane is empty
    return kept.reshape(rows, cols)


@pytest.mark.util
def test_cheapest_sfcsr_window_takes_more_beats_within_a_budget(finn_test_seed: int) -> None:
    """A window whose beats exceed those without windows is only taken within max_beats,
    and only if the beats then take fewer bits."""
    matrix = underfull_lane_mask(np.random.default_rng(finn_test_seed), 8, 192, 12)
    pe, simd, weight_bits = 2, 12, 3
    plain = int(sfcsr_group_beats(matrix, pe, simd).sum())
    windowed = sfcsr_window_beats(matrix, pe, simd, 4)
    # every slot has a weight in 3 of its 4 windows
    assert plain == (8 // pe) * 3
    assert windowed == (8 // pe) * 4
    assert cheapest_sfcsr_window(matrix, pe, simd, weight_bits=weight_bits) == 0
    assert cheapest_sfcsr_window(matrix, pe, simd, False, windowed - 1, weight_bits) == 0
    assert cheapest_sfcsr_window(matrix, pe, simd, False, windowed, weight_bits) == 4
    assert cheapest_sfcsr_window(matrix, pe, simd, False, 10 * windowed, weight_bits) == 4
    # 2 instead of 4 index bits next to 3-bit weights outweigh a third more beats
    plain_bits = plain * sfcsr_word_width(pe, simd, 16, weight_bits)
    assert windowed * sfcsr_word_width(pe, simd, 16, weight_bits, 4) < plain_bits
    weights = encode_sfcsr(matrix, pe, simd, window=4)
    assert weights.beats == windowed
    assert np.array_equal(decode_sfcsr(weights), matrix)
    # with wide weights the index bits do not pay for the beats
    assert cheapest_sfcsr_window(matrix, pe, simd, False, windowed, weight_bits=32) == 0


@pytest.mark.util
@pytest.mark.parametrize("rows, cols, pe, simd", FOLDINGS)
@pytest.mark.parametrize("density", [0.05, 0.3, 1.0])
@pytest.mark.parametrize("weight_bits", [1, 4])
def test_cheapest_sfcsr_window_within_a_budget_matches_brute_force(
    rows: int,
    cols: int,
    pe: int,
    simd: int,
    density: float,
    weight_bits: int,
    finn_test_seed: int,
) -> None:
    """Within the budget the window is the one whose beats take the fewest bits."""
    matrix = random_matrix(np.random.default_rng(finn_test_seed), rows, cols, density)
    input_words = cols // simd
    plain = int(sfcsr_group_beats(matrix, pe, simd).sum())
    for budget in (0, plain, 2 * plain, (rows // pe) * input_words):
        best = (plain * sfcsr_word_width(pe, simd, input_words, weight_bits), 0)
        for window in range(1, input_words + 1):
            if input_words % window or sfidx_width(window) >= sfidx_width(input_words):
                continue
            beats = sfcsr_window_beats(matrix, pe, simd, window)
            if beats <= max(plain, budget):
                bits = beats * sfcsr_word_width(pe, simd, input_words, weight_bits, window)
                best = min(best, (bits, window))
        assert cheapest_sfcsr_window(matrix, pe, simd, False, budget, weight_bits) == best[1]


# ---------------------------------------------------------------------------
# Reordered inputs (sfcsr_reorder): lane_block_order and the search over orders
# ---------------------------------------------------------------------------


def lane_nm_matrix(
    rng: np.random.Generator, rows: int, cols: int, stride: int, m: int = 4, n: int = 1
) -> np.ndarray:
    """Return a matrix that keeps N of every M of the inputs l, l + stride, ... of a row."""
    values = rng.integers(1, 8, size=(rows, cols)) * rng.choice([-1, 1], size=(rows, cols))
    score = rng.random((rows, cols // stride // m, m, stride))
    keep = score.argsort(axis=2).argsort(axis=2) < n
    return values * keep.reshape(rows, cols)


@pytest.mark.util
@pytest.mark.parametrize(
    "cols, simd, stride, words",
    [(288, 36, 12, 4), (96, 12, 4, 4), (48, 8, 2, 3), (16, 4, 4, 4), (12, 6, 2, 1), (8, 4, 1, 2)],
)
def test_lane_block_order_moves_blocks_like_the_core(
    cols: int, simd: int, stride: int, words: int
) -> None:
    """Lane block b of input word t of a window holds block words * b + t of the window, the
    blocks numbered in the order of the inputs (mvu_sfcsr_reorder)."""
    order = lane_block_order(cols, simd, stride, words)
    assert sorted(order) == list(range(cols))
    blocks = simd // stride
    window = simd * words
    for position in range(cols):
        start, rest = divmod(position, window)
        t, lane = divmod(rest, simd)
        b, j = divmod(lane, stride)
        block = words * b + t
        word, lane_block = divmod(block, blocks)
        assert order[position] == start * window + word * simd + lane_block * stride + j


@pytest.mark.util
def test_lane_block_order_leaves_single_blocks_and_single_words_in_order() -> None:
    """With one block per input word or one input word per window nothing moves."""
    assert np.array_equal(lane_block_order(16, 4, 4, 4), np.arange(16))
    assert np.array_equal(lane_block_order(12, 6, 2, 1), np.arange(12))


@pytest.mark.util
@pytest.mark.parametrize("args", [(96, 12, 5, 4), (96, 12, 4, 3), (96, 12, 0, 4), (96, 12, 4, 0)])
def test_lane_block_order_rejects_what_does_not_split(args: tuple[int, int, int, int]) -> None:
    with pytest.raises(FINNInternalError, match="cannot be reordered"):
        lane_block_order(*args)


@pytest.mark.util
@pytest.mark.parametrize(
    "rows, cols, stride, simd", [(8, 288, 12, 36), (16, 96, 4, 12), (8, 64, 2, 8), (6, 64, 4, 8)]
)
def test_lane_block_order_keeps_lane_nm_weights_full(
    rows: int, cols: int, stride: int, simd: int, finn_test_seed: int
) -> None:
    """1:4 weights of a stride that SIMD is a multiple of leave slots idle in their order and
    keep them all full when reordered: every row group takes a quarter of its input words."""
    matrix = lane_nm_matrix(np.random.default_rng(finn_test_seed), rows, cols, stride)
    reordered = matrix[:, lane_block_order(cols, simd, stride, 4)]
    for pe in (1, 2):
        full = (rows // pe) * (cols // simd) // 4
        assert int(sfcsr_group_beats(reordered, pe, simd).sum()) == full
        assert sfcsr_window_beats(reordered, pe, simd, 4) == full
        assert int(sfcsr_group_beats(matrix, pe, simd).sum()) > full
        # the layer computes the same with the reordered inputs
        vector = np.random.default_rng(finn_test_seed).integers(-4, 4, cols)
        weights = encode_sfcsr(reordered, pe, simd, window=4)
        order = lane_block_order(cols, simd, stride, 4)
        assert np.array_equal(sfcsr_matvec(weights, vector[order]), matrix @ vector)


@pytest.mark.util
def test_cheapest_sfcsr_folding_judges_every_order() -> None:
    """With orders every folding is judged in each order, the cost learns which, and the
    result tells the order of the cheapest."""
    rng = np.random.default_rng(0)
    matrix = lane_nm_matrix(rng, 16, 96, 4)
    reordered = {12: [lane_block_order(96, 12, 4, 4)]}
    judged: list[tuple[int, int, int, int]] = []

    def cost(pe: int, simd: int, beats: int, order: int) -> float:
        judged.append((pe, simd, beats, order))
        return pe * simd

    max_cycles = 8
    found = cheapest_sfcsr_folding(
        matrix, max_cycles, max_simd=12, cost=cost, orders=lambda simd: reordered.get(simd, [])
    )
    assert found is not None
    pe, simd, beats, order = found
    # 8 cycles take SIMD 12; reordered, a row group of 1:4 weights takes 2 beats
    assert (simd, order) == (12, 1)
    assert beats == (16 // pe) * 2 <= max_cycles
    assert {o for p, s, _, o in judged if s == 12} == {0, 1}
    assert all(o == 0 for _, s, _, o in judged if s != 12)
    for p, s, b, o in judged:
        ordered = matrix[:, reordered[s][0]] if o else matrix
        assert b == int(sfcsr_group_beats(ordered, p, s).sum())
    # in their order the inputs need more slots for the same cycles
    plain = cheapest_sfcsr_folding(matrix, max_cycles, max_simd=12)
    assert plain is not None and plain[0] * plain[1] > pe * simd


@pytest.mark.util
def test_cheapest_sfcsr_folding_without_further_orders_is_unchanged() -> None:
    """Orders that offer nothing for any SIMD give the folding of the search without them."""
    for max_cycles in (1, 2, 4, 5, 16):
        plain = cheapest_sfcsr_folding(MATRIX, max_cycles)
        with_orders = cheapest_sfcsr_folding(MATRIX, max_cycles, orders=lambda _: [])
        assert with_orders == (None if plain is None else (*plain, 0))

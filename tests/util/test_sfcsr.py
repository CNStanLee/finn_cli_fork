"""Tests for the SF-CSR form of the weights of a folded matrix-vector layer."""

import pytest

import itertools
import math
import numpy as np

from finn.util.exception import FINNInternalError
from finn.util.sfcsr import (
    SFCSRWeights,
    cheapest_sfcsr_folding,
    decode_sfcsr,
    encode_sfcsr,
    out_word_width,
    pack_sfcsr_beats,
    pack_sfcsr_out_words,
    sfcsr_group_beats,
    sfcsr_matvec,
    sfcsr_row_groups,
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

"""SF-CSR, a compressed form of the weights of a folded matrix-vector layer.

A folded layer with a weight matrix of ``rows`` outputs times ``cols`` inputs computes PE
rows at a time, a *row group*, and receives its input as ``cols / SIMD`` *input words* of
SIMD elements each: input ``c`` is element ``c % SIMD`` (its *lane*) of input word
``c // SIMD``. The dense schedule spends one step on every row group and input word,
whether the PE x SIMD weights of that step are zero or not.

SF-CSR (synapse-folded compressed sparse rows) keeps the PE x SIMD *slots* of this
datapath, one multiplier per row of the group and lane, but only stores the nonzero
weights. Slot ``(pe, lane)`` handles the nonzero weights of row ``pe`` of the group that
lie in the columns of its lane, in the order of their columns. Each of them is stored as
its value ``val`` and the index ``sfidx`` of the input word it is multiplied with. Since
the lane of a weight is that of its slot, a slot selects among whole input words and never
among the elements of one.

The weights are stored as a sequence of *beats*. A beat holds one ``(sfidx, val)`` pair for
each of the PE x SIMD slots, and a row group takes as many beats as its fullest slot has
nonzero weights, at least one. Slots that run out of weights earlier are padded with
``val = 0``, which contributes nothing to the result. The flag ``last`` marks the final
beat of every row group.

On a weight stream a beat is one word, see :func:`pack_sfcsr_beats`. Slot ``(pe, lane)``
has the number ``pe * SIMD + lane``, and from the least significant bit the word holds the
weights of all slots, then their input word indices (with windows, the places of the
input words in their windows), then the ``last`` flag::

    [ last | sfidx of slot PE*SIMD-1 ... sfidx of slot 0 | val of slot PE*SIMD-1 ... val of slot 0 ]

A layer therefore needs ``sum(sfcsr_group_beats(...))`` beats per input vector instead of
the ``(rows / PE) * (cols / SIMD)`` steps of the dense schedule. A matrix without zeros
needs exactly as many beats as steps.

The index of a weight does not have to select among all input words. The input words of an
input vector can be cut into *windows* of ``window`` consecutive words, and a row group can
spend a fixed number of beats on each window in turn, as many as the fullest slot of the
matrix has nonzero weights in a window. A weight then only stores the place of its input
word in the window of its beat, which takes ``sfidx_width(window)`` bits. A row group
always takes ``cols / SIMD / window`` times these beats, more than it would need without
windows if its slots are not full. This form therefore suits weights of which every slot
has about the same number in every window, as N:M sparsity along the lanes gives them:
N of every M inputs kept among the inputs ``l, l + S, l + 2S, ...`` of an output, for a
stride S that SIMD divides. See :func:`cheapest_sfcsr_window`.

A row group does not have to consist of consecutive rows. The outputs of a layer leave it
as *output words* of PE rows each, row ``r`` at position ``r % PE`` of output word
``r // PE``. With *regrouping* a row keeps its position, but may be computed in another
row group than the rows of its output word: every position has its rows sorted by the
beats they need, so that rows with many nonzero weights share a row group and fewer slots
are padded. ``out_word`` then tells for every row group and position which output word the
row belongs to, and the layer has to put its results back in order.

The inputs do not have to reach the lanes in their order either. Weights pruned to N:M
along the lanes at a stride S only keep every slot full for a SIMD that divides S. With a
SIMD of ``K * S`` a layer can reorder every window of M input words by blocks of S lanes
(:func:`lane_block_order`) so that the weights hold N:M at the stride SIMD again; its
weights are then stored for the inputs in that order.

Everything here is independent of ONNX and FINN node objects.
"""

import math
import numpy as np
from collections.abc import Callable
from dataclasses import dataclass

from finn.util.exception import FINNInternalError


def sfidx_width(num_input_words: int) -> int:
    """Return the number of bits of an index that selects one of ``num_input_words``.

    The index of a single input word still takes one bit.
    """
    return max(1, (num_input_words - 1).bit_length())


def sfcsr_word_width(
    pe: int, simd: int, num_input_words: int, weight_bits: int, window: int = 0
) -> int:
    """Return the number of bits of one SF-CSR beat.

    A beat holds a weight and an input word index for each of the PE x SIMD slots, plus
    the ``last`` flag. The index selects among the ``window`` input words of a window, or
    among all input words if ``window`` is 0.
    """
    return pe * simd * (weight_bits + sfidx_width(window or num_input_words)) + 1


@dataclass(frozen=True, eq=False)
class SFCSRWeights:
    """Weight matrix of a folded layer in SF-CSR form, see the module documentation.

    Attributes:
        sfidx: Index of the input word that each slot reads, shape (beats, PE, SIMD).
            For padded slots 0, with windows the first input word of the window.
        val: Weight of each slot, shape (beats, PE, SIMD). 0 for padded slots.
        last: Whether a beat is the final one of its row group, shape (beats,).
        num_input_words: Number of input words per input vector, ``cols / SIMD``.
        out_word: Output word that the row at each position of each row group belongs to,
            shape (row groups, PE). None if row group ``g`` computes output word ``g``.
        window: Number of input words per window if the weights are stored with their
            place in a window, 0 if with the index among all input words. With windows
            every row group spends ``window_beats`` beats on each window in turn.
    """

    sfidx: np.ndarray
    val: np.ndarray
    last: np.ndarray
    num_input_words: int
    out_word: np.ndarray | None = None
    window: int = 0

    @property
    def beats(self) -> int:
        """Number of beats of all row groups together."""
        return int(self.val.shape[0])

    @property
    def pe(self) -> int:
        """Number of rows per row group."""
        return int(self.val.shape[1])

    @property
    def simd(self) -> int:
        """Number of inputs per input word."""
        return int(self.val.shape[2])

    @property
    def groups(self) -> int:
        """Number of row groups."""
        return int(np.count_nonzero(self.last))

    @property
    def rows(self) -> int:
        """Number of rows (outputs) of the weight matrix."""
        return self.groups * self.pe

    @property
    def cols(self) -> int:
        """Number of columns (inputs) of the weight matrix."""
        return self.num_input_words * self.simd

    @property
    def group_of_beat(self) -> np.ndarray:
        """Index of the row group that each beat belongs to, shape (beats,)."""
        return np.cumsum(self.last) - self.last

    @property
    def group_beats(self) -> np.ndarray:
        """Number of beats of each row group, shape (groups,)."""
        return np.diff(np.flatnonzero(self.last), prepend=-1)

    @property
    def row_of_slot(self) -> np.ndarray:
        """Row of the weight matrix that each position of each row group computes, shape
        (row groups, PE)."""
        out_word = self.out_word
        if out_word is None:
            out_word = np.arange(self.groups).reshape(self.groups, 1)
        return out_word * self.pe + np.arange(self.pe)

    @property
    def window_beats(self) -> int:
        """Number of beats that a row group spends on a window, 0 without windows."""
        if not self.window or not self.groups:
            return 0
        return self.beats // self.groups // (self.num_input_words // self.window)

    @property
    def stored_sfidx(self) -> np.ndarray:
        """Index that each slot stores, shape (beats, PE, SIMD): the place of its input word
        in its window, or ``sfidx`` itself without windows."""
        return self.sfidx % self.window if self.window else self.sfidx

    def word_width(self, weight_bits: int) -> int:
        """Return the number of bits of one beat for weights of ``weight_bits`` bits."""
        return sfcsr_word_width(self.pe, self.simd, self.num_input_words, weight_bits, self.window)


def _nonzero_slots(matrix: np.ndarray, pe: int, simd: int) -> np.ndarray:
    """Return which weights are nonzero, as (row groups, PE, input words, SIMD)."""
    if matrix.ndim != 2:
        raise FINNInternalError(f"SF-CSR needs a weight matrix, got {matrix.ndim} dimensions")
    rows, cols = matrix.shape
    if pe <= 0 or simd <= 0 or rows % pe != 0 or cols % simd != 0:
        raise FINNInternalError(
            f"SF-CSR needs PE to divide the rows and SIMD to divide the columns of the weight "
            f"matrix, got PE={pe}, SIMD={simd} for {rows} rows and {cols} columns"
        )
    return (matrix != 0).reshape(rows // pe, pe, cols // simd, simd)


def _group_beats(nonzero: np.ndarray) -> np.ndarray:
    """Return the beats of each row group for the nonzero mask of :func:`_nonzero_slots`."""
    slot_nonzeros = nonzero.sum(axis=2)
    return np.maximum(slot_nonzeros.max(axis=(1, 2), initial=0), 1)


def _regrouped(nonzero: np.ndarray) -> np.ndarray:
    """Return the output word of every position of every row group after regrouping, for
    the nonzero mask of :func:`_nonzero_slots`, shape (row groups, PE)."""
    # the beats a row needs by itself: the nonzero weights of its fullest slot
    row_beats = nonzero.sum(axis=2).max(axis=2, initial=0)
    # per position the output words in the order of falling beats, ties in their own order
    return np.argsort(-row_beats, axis=0, kind="stable")


def sfcsr_row_groups(matrix: np.ndarray, pe: int, simd: int) -> np.ndarray:
    """Regroup the rows of a weight matrix so that it takes the fewest beats in SF-CSR form.

    Row ``r`` is at position ``r % PE`` of output word ``r // PE``. A row group computes
    one row of every position. Sorting the rows of every position by the beats they need
    and giving row group ``g`` the ``g``-th of each puts rows with many nonzero weights
    together, which takes the fewest beats among all ways to regroup the rows that keep
    them at their positions.

    Args:
        matrix: Weight matrix of shape (rows, cols), one row per output.
        pe: Number of rows per row group, has to divide the rows.
        simd: Number of inputs per input word, has to divide the columns.

    Returns:
        The output word that the row at each position of each row group belongs to, shape
        (rows / PE, PE): row group ``g`` computes the rows ``out_word[g] * PE + arange(PE)``.
    """
    return _regrouped(_nonzero_slots(matrix, pe, simd))


def _regroup_rows(matrix: np.ndarray, pe: int, out_word: np.ndarray) -> np.ndarray:
    """Return a weight matrix with its rows in the order that row groups compute them."""
    return matrix[(out_word * pe + np.arange(pe)).reshape(-1)]


def sfcsr_group_beats(matrix: np.ndarray, pe: int, simd: int, regroup: bool = False) -> np.ndarray:
    """Return how many beats each row group of a weight matrix takes in SF-CSR form.

    This is the largest number of nonzero weights that any of the PE x SIMD slots of the
    group has to handle, and one for a group without nonzero weights. Their sum is the
    number of beats of the whole matrix, without encoding it.

    Args:
        matrix: Weight matrix of shape (rows, cols), one row per output.
        pe: Number of rows per row group, has to divide the rows.
        simd: Number of inputs per input word, has to divide the columns.
        regroup: Whether the rows are regrouped, see :func:`sfcsr_row_groups`.

    Returns:
        The number of beats of each row group, shape (rows / PE,).
    """
    nonzero = _nonzero_slots(matrix, pe, simd)
    if regroup:
        position = np.arange(pe)
        nonzero = nonzero[_regrouped(nonzero), position]
    return _group_beats(nonzero)


def _window_beats(nonzero: np.ndarray, window: int) -> int:
    """Return the beats per window for the nonzero mask of :func:`_nonzero_slots`: the most
    nonzero weights that any slot has in one window, at least one."""
    groups, pe, words, simd = nonzero.shape
    if window <= 0 or words % window != 0:
        raise FINNInternalError(
            f"SF-CSR needs the window to divide the input words, got a window of {window} "
            f"for {words} input words"
        )
    in_window = nonzero.reshape(groups, pe, words // window, window, simd).sum(axis=3)
    return max(int(in_window.max(initial=0)), 1)


def sfcsr_window_beats(matrix: np.ndarray, pe: int, simd: int, window: int) -> int:
    """Return how many beats a weight matrix takes in SF-CSR form with windows.

    Every row group spends on every window as many beats as the fullest slot of the matrix
    has nonzero weights in a window, at least one. Regrouping the rows does not change it.

    Args:
        matrix: Weight matrix of shape (rows, cols), one row per output.
        pe: Number of rows per row group, has to divide the rows.
        simd: Number of inputs per input word, has to divide the columns.
        window: Number of input words per window, has to divide the input words.

    Returns:
        The number of beats of all row groups together.
    """
    nonzero = _nonzero_slots(matrix, pe, simd)
    groups, _, words, _ = nonzero.shape
    return groups * (words // window) * _window_beats(nonzero, window)


def cheapest_sfcsr_window(
    matrix: np.ndarray,
    pe: int,
    simd: int,
    regroup: bool = False,
    max_beats: int | None = None,
    weight_bits: int = 1,
) -> int:
    """Find the window that stores a weight matrix in SF-CSR form in the fewest bits.

    With a window every row group takes the same beats, which are more than without
    windows unless every row group has a slot that is full in every window. A window is
    only considered if its indices are shorter than those among all input words and if it
    does not take more beats than ``max_beats``, or than the matrix takes without windows
    if that is more.

    Args:
        matrix: Weight matrix of shape (rows, cols), one row per output.
        pe: Number of rows per row group, has to divide the rows.
        simd: Number of inputs per input word, has to divide the columns.
        regroup: Whether the matrix would be stored with regrouped rows without windows.
        max_beats: Beats that the matrix may take with windows. None: no more than without.
        weight_bits: Number of bits of a weight, for the bits of a beat.

    Returns:
        The window with which the beats of the matrix take the fewest bits, the smallest
        of several, or 0 if the matrix takes the fewest bits without windows.
    """
    nonzero = _nonzero_slots(matrix, pe, simd)
    groups, _, words, _ = nonzero.shape
    beats = int(sfcsr_group_beats(matrix, pe, simd, regroup).sum())
    limit = beats if max_beats is None else max(beats, max_beats)
    best, best_bits = 0, beats * sfcsr_word_width(pe, simd, words, weight_bits)
    for window in _divisors(words):
        if sfidx_width(window) >= sfidx_width(words):
            break
        window_beats = groups * (words // window) * _window_beats(nonzero, window)
        bits = window_beats * sfcsr_word_width(pe, simd, words, weight_bits, window)
        if window_beats <= limit and bits < best_bits:
            best, best_bits = window, bits
    return best


def sfcsr_windows(matrix: np.ndarray, pe: int, simd: int, max_beats: int) -> list[int]:
    """Return the windows that store a weight matrix in SF-CSR form with shorter indices than
    those among all input words within a number of beats, the shortest first.

    A longer window takes longer indices, which make the words of the weight memory wider,
    and no more beats, which are its words. Windows that take as many beats as a shorter one
    are left out. What remains are the choices between a narrow and a shallow weight memory,
    of which the cheapest depends on the memory (see :func:`cheapest_sfcsr_window` for the
    one with the fewest bits).

    Args:
        matrix: Weight matrix of shape (rows, cols), one row per output.
        pe: Number of rows per row group, has to divide the rows.
        simd: Number of inputs per input word, has to divide the columns.
        max_beats: Largest number of beats per input vector.

    Returns:
        The input words per window of every choice.
    """
    nonzero = _nonzero_slots(matrix, pe, simd)
    groups, _, words, _ = nonzero.shape
    windows: list[int] = []
    fewest = None
    for window in _divisors(words):
        if sfidx_width(window) >= sfidx_width(words):
            break
        beats = groups * (words // window) * _window_beats(nonzero, window)
        if beats <= max_beats and (fewest is None or beats < fewest):
            windows.append(window)
            fewest = beats
    return windows


def _divisors(number: int) -> list[int]:
    """Return the divisors of a positive number in ascending order."""
    return [d for d in range(1, number + 1) if number % d == 0]


def lane_block_order(cols: int, simd: int, stride: int, words: int) -> np.ndarray:
    """Return the order of the inputs of a layer that reorders every window of input words
    by blocks of lanes (``sfcsr_reorder`` of ``MVAU_rtl``).

    The ``words`` input words of a window hold ``K * words`` blocks of ``stride`` inputs,
    ``K = simd / stride``, numbered in the order of the inputs: block ``n`` is lane block
    ``n % K`` of input word ``n // K``. After reordering, lane block ``b`` of input word
    ``t`` of the window holds block ``words * b + t``. So the ``words`` inputs at place
    ``j`` of the blocks ``words * b`` to ``words * b + words - 1``, which follow each other
    at the stride ``stride`` and form a group of lane N:M weights with groups of ``words``
    (see :mod:`finn.util.lane_nm`), all reach lane ``b * stride + j``, one in each input
    word of the window. Such weights therefore hold N:M at the stride SIMD in this order.

    Args:
        cols: Number of inputs of the layer, a multiple of ``simd * words``.
        simd: Number of inputs per input word, a multiple of ``stride``.
        stride: Number of lanes per block.
        words: Number of input words per window.

    Returns:
        For every position of the reordered input vector the input that it holds, shape
        (cols,): the weights for the reordered inputs are ``matrix[:, order]``.
    """
    if stride <= 0 or simd % stride or words <= 0 or cols % (simd * words):
        raise FINNInternalError(
            f"{cols} inputs in words of {simd} cannot be reordered in blocks of {stride} lanes "
            f"within windows of {words} input words"
        )
    windows = cols // (simd * words)
    # input (window, b, t, j) goes to position (window, t, b, j)
    order = np.arange(cols).reshape(windows, simd // stride, words, stride)
    return order.transpose(0, 2, 1, 3).reshape(cols)


def cheapest_sfcsr_folding(
    matrix: np.ndarray,
    max_cycles: int,
    max_simd: int | None = None,
    cost: Callable[..., float] | None = None,
    regroup: bool = False,
    orders: Callable[[int], list[np.ndarray]] | None = None,
) -> tuple[int, int, int] | tuple[int, int, int, int] | None:
    """Find the cheapest folding that processes a weight matrix in SF-CSR form within a
    number of cycles per input vector.

    A layer with PE x SIMD slots takes the larger of its ``cols / SIMD`` input words and
    its SF-CSR beats in cycles per input vector. A folding costs its number of slots unless
    ``cost`` says otherwise. Among the cheapest foldings that stay within ``max_cycles``,
    the one with the fewest slots is returned, among those the one with the fewest cycles,
    and among those the one with the smallest SIMD.

    Args:
        matrix: Weight matrix of shape (rows, cols), one row per output.
        max_cycles: Largest number of cycles per input vector the layer may take.
        max_simd: Largest SIMD to consider, any divisor of the columns if None.
        cost: Returns the cost of a folding from its PE, SIMD and SF-CSR beats, infinity
            for a folding that is not to be used. Called for every folding that stays
            within ``max_cycles``.
        regroup: Whether the rows are regrouped, see :func:`sfcsr_row_groups`.
        orders: Returns for a SIMD further orders of the inputs, such as those of
            :func:`lane_block_order`, in which every folding with that SIMD is judged as
            well. ``cost`` then gets a fourth argument, the number of the order: 0 for the
            inputs in their order, ``i + 1`` for the ``i``-th of the list. Of two variants
            that are equal otherwise, the one with the lower number is taken.

    Returns:
        ``(PE, SIMD, beats)`` of the cheapest folding, with ``orders`` followed by the number
        of its order, or None if no folding stays within ``max_cycles``.
    """
    if matrix.ndim != 2:
        raise FINNInternalError(f"SF-CSR needs a weight matrix, got {matrix.ndim} dimensions")
    rows, cols = matrix.shape
    nonzeros = int(np.count_nonzero(matrix))
    foldings = sorted(
        (pe * simd, simd, pe)
        for pe in _divisors(rows)
        for simd in _divisors(cols)
        if max_simd is None or simd <= max_simd
    )
    reordered: dict[int, list[np.ndarray]] = {}  # the matrix in the further orders of a SIMD
    # cost, slots, cycles, SIMD, PE, order, beats
    best: tuple[float, int, int, int, int, int, int] | None = None
    for slots, simd, pe in foldings:
        if cost is None and best is not None and slots > best[1]:
            break  # all foldings with the fewest slots have been judged
        input_words = cols // simd
        # a row group takes at least one beat, and a beat holds at most one weight per slot
        if max(input_words, rows // pe, -(-nonzeros // slots)) > max_cycles:
            continue
        if orders is not None and simd not in reordered:
            reordered[simd] = [matrix[:, order] for order in orders(simd)]
        for number, variant in enumerate([matrix, *reordered.get(simd, [])]):
            beats = int(sfcsr_group_beats(variant, pe, simd, regroup).sum())
            cycles = max(input_words, beats)
            if cycles > max_cycles:
                continue
            if cost is None:
                price: float = slots
            elif orders is None:
                price = cost(pe, simd, beats)
            else:
                price = cost(pe, simd, beats, number)
            if price == math.inf:
                continue
            candidate = (price, slots, cycles, simd, pe, number, beats)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        return None
    if orders is None:
        return best[4], best[3], best[6]
    return best[4], best[3], best[6], best[5]


def encode_sfcsr(
    matrix: np.ndarray, pe: int, simd: int, regroup: bool = False, window: int = 0
) -> SFCSRWeights:
    """Convert a weight matrix into SF-CSR form for the given folding.

    Args:
        matrix: Weight matrix of shape (rows, cols), one row per output.
        pe: Number of rows per row group, has to divide the rows.
        simd: Number of inputs per input word, has to divide the columns.
        regroup: Whether the rows are regrouped, see :func:`sfcsr_row_groups`.
        window: Number of input words per window to store the weights with their place in
            a window, has to divide the input words. 0 for indices among all input words.

    Returns:
        The SF-CSR form of the matrix, with ``val`` in the data type of the matrix.
    """
    out_word = None
    if regroup:
        out_word = sfcsr_row_groups(matrix, pe, simd)
        matrix = _regroup_rows(matrix, pe, out_word)
    nonzero = _nonzero_slots(matrix, pe, simd)
    groups, _, words, _ = nonzero.shape
    group, row, word, lane = np.nonzero(nonzero)
    if window:
        # every row group has the same beats for every window, and the position of a
        # nonzero weight among those of its slot in its window is its beat of them
        per_window = _window_beats(nonzero, window)
        group_beats = np.full(groups, (words // window) * per_window)
        in_window = nonzero.reshape(groups, pe, words // window, window, simd)
        position = (np.cumsum(in_window, axis=3) - 1).reshape(nonzero.shape)
        beat_of_group = (word // window) * per_window + position[group, row, word, lane]
    else:
        # the position of a nonzero weight among the nonzero weights of its slot is the
        # beat of its row group that it is stored in
        group_beats = _group_beats(nonzero)
        beat_of_group = (np.cumsum(nonzero, axis=2) - 1)[group, row, word, lane]
    first_beat = np.cumsum(group_beats) - group_beats
    beats = int(group_beats.sum())
    sfidx = np.zeros((beats, pe, simd), dtype=np.int64)
    if window and beats:
        # a padded slot reads the first input word of the window of its beat
        window_of_beat = (np.arange(beats) - np.repeat(first_beat, group_beats)) // per_window
        sfidx += (window_of_beat * window).reshape(beats, 1, 1)
    val = np.zeros((beats, pe, simd), dtype=matrix.dtype)
    beat = first_beat[group] + beat_of_group
    sfidx[beat, row, lane] = word
    val[beat, row, lane] = matrix.reshape(nonzero.shape)[group, row, word, lane]
    last = np.zeros(beats, dtype=bool)
    last[first_beat + group_beats - 1] = True
    return SFCSRWeights(
        sfidx=sfidx,
        val=val,
        last=last,
        num_input_words=words,
        out_word=out_word,
        window=window,
    )


def decode_sfcsr(weights: SFCSRWeights) -> np.ndarray:
    """Convert weights in SF-CSR form back into a weight matrix of shape (rows, cols)."""
    matrix = np.zeros((weights.rows, weights.cols), dtype=weights.val.dtype)
    beat, row, lane = np.nonzero(weights.val)
    rows = weights.row_of_slot[weights.group_of_beat[beat], row]
    cols = weights.sfidx[beat, row, lane] * weights.simd + lane
    matrix[rows, cols] = weights.val[beat, row, lane]
    return matrix


def sfcsr_matvec(weights: SFCSRWeights, vector: np.ndarray) -> np.ndarray:
    """Multiply weights in SF-CSR form with an input vector, following the beats.

    Every slot of every beat multiplies its weight with the element of its lane of the
    input word that its index selects, and the products of a row are accumulated over the
    lanes and the beats of its row group. With regrouped rows every result is then put at
    the position of its row. This is the computation of a layer that processes SF-CSR
    weights, and equals ``decode_sfcsr(weights) @ vector``.

    Args:
        weights: Weights in SF-CSR form.
        vector: Input vector of shape (cols,).

    Returns:
        The output vector of shape (rows,).
    """
    vector = np.asarray(vector)
    if vector.shape != (weights.cols,):
        raise FINNInternalError(
            f"SF-CSR weights for {weights.cols} inputs applied to an input of shape "
            f"{vector.shape}"
        )
    cols = weights.sfidx * weights.simd + np.arange(weights.simd)
    row_products = (weights.val * vector[cols]).sum(axis=2)
    accumulators = np.zeros((weights.groups, weights.pe), dtype=row_products.dtype)
    np.add.at(accumulators, weights.group_of_beat, row_products)
    # a row group computes one row of every position, which regrouping takes from another
    # output word
    output = np.zeros(weights.rows, dtype=row_products.dtype)
    output[weights.row_of_slot] = accumulators
    return output


def pack_sfcsr_beats(weights: SFCSRWeights, weight_bits: int) -> list[int]:
    """Pack every beat of weights in SF-CSR form into one word of a weight stream.

    The layout of a word is given in the module documentation. Negative weights are stored
    in two's complement.

    Args:
        weights: Weights in SF-CSR form with integer values.
        weight_bits: Number of bits of a weight. Every weight has to fit into it, as a
            signed or as an unsigned number.

    Returns:
        One integer of ``weights.word_width(weight_bits)`` bits per beat.
    """
    val = np.asarray(weights.val)
    if not np.array_equal(val, np.round(val)):
        raise FINNInternalError("SF-CSR weights have to be integers to be packed into words")
    val = val.astype(np.int64)
    if val.size and not -(1 << (weight_bits - 1)) <= val.min() <= val.max() < (1 << weight_bits):
        raise FINNInternalError(
            f"SF-CSR weights from {val.min()} to {val.max()} do not fit into {weight_bits} bits"
        )
    index_bits = sfidx_width(weights.window or weights.num_input_words)
    beats = weights.beats
    slots = weights.pe * weights.simd

    def field_bits(values: np.ndarray, bits: int) -> np.ndarray:
        """Return the bits of every slot value, least significant first, slot 0 first."""
        slot_bits = (values.reshape(beats, slots, 1) >> np.arange(bits)) & 1
        return slot_bits.reshape(beats, slots * bits)

    word_bits = np.concatenate(
        [
            field_bits(val, weight_bits),
            field_bits(weights.stored_sfidx.astype(np.int64), index_bits),
            weights.last.reshape(beats, 1),
        ],
        axis=1,
    ).astype(np.uint8)
    word_bytes = np.packbits(word_bits, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in word_bytes]


def out_word_width(groups: int) -> int:
    """Return the number of bits of the index of one of ``groups`` output words, at least
    one."""
    return max(1, (groups - 1).bit_length())


def pack_sfcsr_out_words(weights: SFCSRWeights) -> int:
    """Pack the output words of regrouped weights into one number.

    From the least significant bit the number holds, for every row group and every position
    of it, the index of the output word that the row belongs to in
    ``out_word_width(groups)`` bits: that of position ``pe`` of row group ``g`` starts at
    bit ``(g * PE + pe) * out_word_width(groups)``. Weights without regrouping give the
    identity, output word ``g`` for every position of row group ``g``.

    Args:
        weights: Weights in SF-CSR form.

    Returns:
        An integer of ``groups * PE * out_word_width(groups)`` bits.
    """
    width = out_word_width(weights.groups)
    words = (weights.row_of_slot // weights.pe).reshape(-1)
    return sum(int(word) << (slot * width) for slot, word in enumerate(words))

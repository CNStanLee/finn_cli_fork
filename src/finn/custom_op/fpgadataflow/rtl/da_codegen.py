# Copyright (C) 2026, Paderborn University
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of FINN nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Constant-weight compute cores for the RTL MVAU via distributed arithmetic.

The functions in this module turn a constant weight matrix into a pipelined,
multiplier-free adder graph using the ``alkaid`` package (formerly ``da4ml``,
Sun et al., "da4ml: Distributed Arithmetic for Real-time Neural Networks on
FPGAs", TRETS 2026) and wrap the generated Verilog so that it can be dropped
into FINN's ``MVAU_rtl`` with ``mem_mode="internal_embedded"``.

Everything here is independent of ONNX and FINN node objects so that it can be
unit tested without Vivado. The only FINN dependencies are the ``DataType``
class (qonnx) and the ``FINNUserError`` exception.

Bus layout between FINN and the generated core (see also ``mvu_da_axi_wrapper.v``):

* FINN presents one input vector per beat, element ``i`` at bits
  ``[i*ACTIVATION_WIDTH +: ACTIVATION_WIDTH]``. BIPOLAR activations travel as
  single bits (0 for -1, 1 for +1), exactly as for the other MVAU backends.
* The alkaid io wrapper exposes the same layout with per-element slots of
  uniform width (``inp_slot_width``, asserted to equal ``ACTIVATION_WIDTH``).
* The alkaid output bus holds ``MH`` slots of ``out_slot_width`` bits. Slot
  ``pe`` carries ``y[pe] * 2**out_frac`` in two's complement if any output can
  be negative (``out_signed``), unsigned otherwise. ``out_frac`` is <= 0 (it is
  negative when every output is a multiple of a power of two), so the wrapper
  sign/zero-extends each slot to ``ACCU_WIDTH`` and shifts it left by
  ``out_shift_left = -out_frac``.
"""

import hashlib
import importlib.metadata
import math
import numpy as np
import re
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finn.util.exception import FINNUserError

if TYPE_CHECKING:
    from qonnx.core.datatype import BaseDataType

# Names of the shared alkaid Verilog primitives that the generated adder graph
# may instantiate. Every one of them is copied next to the generated core with a
# node-specific prefix so that several DA cores can coexist in one Vivado project.
DA_PRIMITIVE_MODULES = (
    "shift_adder",
    "negative",
    "ternary_adder",
    "mux",
    "binop",
    "multiplier",
)

# Weights are handled as float32 inside alkaid; integers with more bits than the
# float32 mantissa would be rounded.
DA_MAX_WEIGHT_BITS = 24

# Mapping from the target clock period to alkaid's per-stage latency budget.
# alkaid's latency unit is a surrogate delay (~1.1 units per adder level plus a
# small width-dependent carry term). Calibration (CI sweep microbenchmark_da,
# xczu28dr-2, 10 ns, 16..64 x 16..64, UINT4/INT8/BIPOLAR activations, INT4/INT8/
# BIPOLAR weights): with 0.85 units per ns every design met timing, with a slack
# of 0.2 ns for 64x64 INT8xINT8 up to 6.4 ns for the small 4-bit layers.
DA_LATENCY_CUTOFF_PER_NS = 0.85
# Fused layers: five sparse MLPs (JSC, UNSW-NB15; 2.7k to 6.6k LUTs) on an xczu7ev-2 met a 2 ns
# clock with 1.05 and with 1.25 units per ns, once the constant adders and negations
# that the activations bring had their delay (_with_constant_adder_delay). A single matrix keeps
# the budget above, which was calibrated with larger dense matrices.
DA_FUSED_LATENCY_CUTOFF_PER_NS = 1.25
DA_MIN_LATENCY_CUTOFF = 1.0

# LUT-per-cost-unit factor for resource estimation. alkaid's ``cost`` is the
# number of active result bits of all adders in the graph. Calibration on the
# same sweep: LUT(stitched node) = 0.99 * cost + 1.93 * output bits + 302 (9 %
# mean error over 28 designs); a hierarchical synthesis attributes 1.03 LUT per
# cost unit to the core and one LUT per output bit to the SRL output queue of the
# bracket, the rest is the TLastMarker and stitching overhead outside the node.
DA_LUT_PER_COST_BIT = 1.0

# LUTs per bit of the adders of a fused graph, see :func:`adder_graph_luts`: for two and three
# operands (widest adder, LUTs per bit) in steps. The smallest adders share LUTs with the logic
# around them, wide ones are carry chains, three operands of 4 to 8 bits are added in LUTs
# without one. Calibrated with 20 fused cores after place and route: classifiers for JSC and
# UNSW-NB15 (0.3k to 6.5k LUTs, uniform and per-weight bit widths) and four 576 x 64
# convolution kernels of a ResNet-18 (24k to 27k LUTs). The estimate is 0.91 to 1.23 of the
# measured LUTs, up to 1.39 for the five cores below 650 LUTs; alkaid's cost is 0.82 to 1.74.
FUSED_LUT_PER_BIT = {
    2: ((5, 0.5), (math.inf, 1.0)),
    3: ((3, 0.8), (8, 1.7), (math.inf, 1.2)),
}
# A comparison with a constant, of which only the sign is used: 0.7 LUTs for 6 bits, 1.8 for 10
FUSED_LUT_PER_COMPARED_BIT = 0.15


@dataclass
class DACore:
    """Result of :func:`build_da_core`: generated Verilog plus interface facts."""

    top_name: str
    """Name of the pipelined alkaid core module (registered input and output)."""
    wrapper_name: str
    """Name of the alkaid io wrapper around ``top_name`` exposing uniform slots."""
    files: dict[str, str]
    """Mapping from file name (``<module>.v``) to Verilog text."""
    latency_cycles: int
    """Cycles from presenting ``model_inp`` to a valid ``model_out`` (registers on the path)."""
    n_stages: int
    """Number of combinational pipeline stages."""
    mw: int
    mh: int
    inp_slot_width: int
    core_inp_width: int
    out_slot_width: int
    out_signed: bool
    out_shift_left: int
    core_out_width: int
    cost: float
    """alkaid's cost estimate (active adder result bits) for the graph."""
    luts: float
    """LUT estimate from the widths of the adders, see :func:`adder_graph_luts`."""
    adders: int
    """Number of two- and three-input adders in the graph (incl. constant adds)."""
    depth: float
    """Maximum surrogate latency of the combinational graph before pipelining."""
    latency_cutoff: float
    """Per-stage surrogate latency budget that was used for pipelining."""
    golden: Callable[[np.ndarray], np.ndarray] = field(repr=False)
    """Bit-exact reference: takes FINN-encoded inputs of shape (N, MW), returns (N, MH)."""
    comb: object = field(repr=False, default=None)
    """The alkaid ``CombLogic`` program (kept for inspection, not serializable)."""
    notice: str = ""
    """Third-party notice for the copied alkaid primitives (empty if none were copied)."""
    act_modes: list[str] = field(default_factory=list)
    """For a fused core (:func:`build_fused_core`): how each threshold layer was built,
    ``shift`` or ``compare``."""


def _require(cond: bool, msg: str) -> None:
    """Raise a ``FINNUserError`` with ``msg`` unless ``cond`` holds."""
    if not cond:
        raise FINNUserError(msg)


def _import_alkaid() -> dict[str, Any]:
    """Import the alkaid package lazily so that FINN itself does not depend on it
    at import time and a missing wheel yields an actionable error."""
    try:
        from alkaid.codegen.rtl.verilog import fsm_logic_gen, generate_io_wrapper
        from alkaid.trace import FVArray, HWConfig, to_pipeline, trace
        from alkaid.trace.passes import dead_code_elimin, fuse_ternary_adders
        from alkaid.trace.passes.surrogate import add_surrogate
    except ImportError as e:  # pragma: no cover - environment dependent
        raise FINNUserError(
            "The distributed-arithmetic MVAU requires the 'alkaid' package "
            "(formerly 'da4ml'), which could not be imported. Install it into the "
            f"FINN+ environment (poetry install) to use mem_mode=internal_embedded "
            f"on MVAU_rtl. Original error: {e}"
        ) from e
    return {
        "FVArray": FVArray,
        "HWConfig": HWConfig,
        "trace": trace,
        "to_pipeline": to_pipeline,
        "fsm_logic_gen": fsm_logic_gen,
        "generate_io_wrapper": generate_io_wrapper,
        "dead_code_elimin": dead_code_elimin,
        "fuse_ternary_adders": fuse_ternary_adders,
        "add_surrogate": add_surrogate,
    }


def _primitive_source_dir() -> str:
    """Return the directory holding alkaid's Verilog primitive modules."""
    import alkaid.codegen.rtl.verilog as vpkg

    return str(Path(vpkg.__file__).parent / "source")


# Attribution for the alkaid primitives that end up in the generated design. The
# primitives are LGPL-3.0-or-later library code; the files generated from the
# weights (stages, pipeline, io wrapper, tables) are tool output and not covered.
ALKAID_URL = "https://github.com/calad0i/alkaid"
ALKAID_COPYRIGHT = "Copyright (C) Chang Sun and the alkaid contributors"
ALKAID_NOTICE_FILE = "NOTICE_alkaid.txt"
ALKAID_LICENSE_FILES = ("LICENSE.LGPL-3.0.txt", "LICENSE.GPL-3.0.txt")
"""License texts shipped in ``finn-rtllib/mvu_da/third_party/alkaid`` and copied
next to the notice when a core is generated."""


def alkaid_version() -> str:
    """Return the installed alkaid version, or ``"unknown"`` without package metadata."""
    try:
        return importlib.metadata.version("alkaid")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _primitive_header(primitive: str, prefix: str, version: str) -> str:
    """Return the Verilog comment that heads a copied alkaid primitive file."""
    return f"""\
// ---------------------------------------------------------------------------
// Modified copy of `{primitive}.v` from alkaid {version} ({ALKAID_URL}),
// {ALKAID_COPYRIGHT}.
// alkaid is free software under the GNU Lesser General Public License,
// version 3 or (at your option) any later version (LGPL-3.0-or-later).
// This file is distributed WITHOUT ANY WARRANTY; see {ALKAID_LICENSE_FILES[0]}
// and {ALKAID_LICENSE_FILES[1]} next to it for the terms.
// Modification by FINN+: the identifier of the Verilog module below carries the
// prefix `{prefix}` so that several cores can coexist in one design.
// Further details: {ALKAID_NOTICE_FILE} in this directory.
// ---------------------------------------------------------------------------

"""


def alkaid_notice(top_name: str, copied: dict[str, str], version: str) -> str:
    """Return the third-party notice for a generated core.

    Args:
        top_name: Name of the core (prefix of every generated file).
        copied: Mapping from the emitted file name to the alkaid primitive it copies.
        version: alkaid version the primitives were taken from.
    """
    listing = "\n".join(f"  {dst}  (from alkaid's {src}.v)" for dst, src in sorted(copied.items()))
    return f"""\
Third-party notice for the distributed-arithmetic core {top_name}
{"=" * (50 + len(top_name))}

The following Verilog files are modified copies of library sources of
alkaid {version} ({ALKAID_URL}, PyPI package "alkaid"),
{ALKAID_COPYRIGHT}:

{listing}

alkaid is free software: you can redistribute it and/or modify it under the
terms of the GNU Lesser General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version. It is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. The text of the GNU Lesser General Public
License is in {ALKAID_LICENSE_FILES[0]} and the GNU General Public License it
supplements is in {ALKAID_LICENSE_FILES[1]}, both next to this file.

Modification by FINN+ (https://github.com/eki-project/finn-plus): the Verilog
module identifiers in the files above carry the prefix "{top_name}_" so that
several cores can coexist in one design. Nothing else was changed.

The other files of this core ({top_name}.v, {top_name}_logic*.v,
{top_name}_tables.v, {top_name}_wrapper.v and the AXI wrapper) were generated
by alkaid and FINN+ from the weights of the model. They contain no alkaid
library code and this notice does not apply to them.
"""


def latency_cutoff_from_clk(clk_ns: float, fused: bool = False) -> float:
    """Return alkaid's per-stage latency budget for a target clock period in ns, for a single
    matrix or for fused layers."""
    _require(clk_ns > 0, f"Target clock period must be positive, got {clk_ns} ns.")
    per_ns = DA_FUSED_LATENCY_CUTOFF_PER_NS if fused else DA_LATENCY_CUTOFF_PER_NS
    return max(DA_MIN_LATENCY_CUTOFF, per_ns * float(clk_ns))


def prefix_module_names(text: str, prefix: str, names: Iterable[str]) -> str:
    """Rename every whole-word occurrence of the module names in ``names`` by
    prepending ``prefix``. Used to make alkaid's shared primitive and stage
    module names unique per node."""
    for name in sorted(set(names), key=len, reverse=True):
        if name.startswith(prefix):
            continue
        text = re.sub(rf"(?<![\w$]){re.escape(name)}(?![\w$])", prefix + name, text)
    return text


def module_names_in(text: str) -> list[str]:
    """Return the names of all modules declared in a Verilog source text."""
    return re.findall(r"^\s*module\s+([A-Za-z_][\w$]*)", text, flags=re.MULTILINE)


def _input_kif(idt: "BaseDataType", mw: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return alkaid (k, i, f) arrays describing the FINN-encoded input elements."""
    if idt.get_canonical_name() == "BIPOLAR":
        k, i = 0, 1
    else:
        k = 1 if idt.signed() else 0
        i = idt.bitwidth() - k
    return np.full(mw, k), np.full(mw, i), np.zeros(mw, dtype=int)


# Adder graphs by problem digest. One build solves every layer several times
# (resource estimate, IP generation, the isolated copies of the FIFO sizing) and
# the solver time grows about cubically with the layer size (seconds for 64x64,
# 20 min for a dense 256x256 INT3 matrix), so the combinational solution is kept
# for the lifetime of the process. Pipelining and code generation depend on the
# clock target and the node name and are cheap, they are redone on every call.
DA_SOLUTION_CACHE_SIZE = 32
_solution_cache: dict[str, object] = {}
_solution_cache_lock = threading.Lock()


def clear_da_solution_cache() -> None:
    """Forget all cached adder graphs."""
    with _solution_cache_lock:
        _solution_cache.clear()


def _with_ops(comb: Any, ops: list[Any], out_idxs: list[int]) -> Any:
    """Return ``comb`` with other operations and the indices of its outputs among them."""
    from alkaid.types import CombLogic

    return CombLogic(
        comb.shape,
        comb.inp_shifts,
        out_idxs,
        comb.out_shifts,
        comb.out_negs,
        ops,
        comb.carry_size,
        comb.adder_size,
        comb.lookup_tables,
    )


def _comparisons(comb: Any) -> set[int]:
    """Return the constant adders of ``comb`` of which only one bit is used, like the sign of
    ``x - t`` in the comparison of ``x`` with a threshold ``t``."""
    uses: list[list[int]] = [[] for _ in comb.ops]
    for i, op in enumerate(comb.ops):
        for j in op.input_ids:
            uses[j].append(i)
    outputs = set(comb.out_idxs)

    def one_bit(i: int) -> bool:
        if i in outputs:
            return False
        users = [(j, comb.ops[j]) for j in uses[i]]
        return all(
            one_bit(j) if op.opcode == -2 else op.opcode == 3 and sum(op.qint.kif) <= 1
            for j, op in users
        )

    return {i for i, op in enumerate(comb.ops) if op.opcode == 4 and one_bit(i)}


def _merge_constant_adders(comb: Any) -> Any:
    """Return ``comb`` with its constant adders merged into the adders next to them.

    The matrix product of a layer often gives ``-y``, to which the trace adds the offset of the
    activation and which it then negates: ``-(x + c)`` takes two carry chains, ``(-c) - x`` takes
    one. Likewise ``(a + b) + c`` becomes a sum with a constant operand, which the ternary adder
    fusion can take as one adder. Only values without another use are merged, and comparisons
    stay as they are: synthesis reduces them to a few LUTs, an adder would cost more.
    """
    from alkaid.trace.passes.surrogate import cost_cadd
    from alkaid.types import Op, QInterval

    refs = comb.ref_count
    comparisons = _comparisons(comb)
    negated = {  # constant adder -> the negation that is its only use
        op.addr[0]
        for op in comb.ops
        if op.opcode == -2 and comb.ops[op.addr[0]].opcode == 4 and refs[op.addr[0]] == 1
    } - comparisons
    ops: list[Any] = []
    index = {-1: -1}

    def constant(value: int, fractional: int) -> int:
        """Append the constant ``value * 2**-fractional`` and return its index."""
        zeros = (value & -value).bit_length() - 1 if value else 0
        step = 2.0 ** (zeros - fractional)
        number = value >> zeros
        ops.append(Op((), 5, (number,), QInterval(number * step, number * step, step), 0.0, 0.0))
        return len(ops) - 1

    for i, op in enumerate(comb.ops):
        if i in negated:
            continue
        if op.opcode == -2 and op.addr[0] in negated:
            adder = comb.ops[op.addr[0]]
            offset = constant(-adder.data[0], adder.data[1])
            ops.append(op._replace(addr=(offset, index[adder.addr[0]]), opcode=1, data=(0,)))
        elif (
            op.opcode == 4
            and i not in comparisons
            and refs[op.addr[0]] == 1
            and comb.ops[op.addr[0]].opcode in (0, 1)
            and cost_cadd(op.qint, op.data[0], op.data[1]) > 0
        ):
            offset = constant(op.data[0], op.data[1])
            ops.append(op._replace(addr=(index[op.addr[0]], offset), opcode=0, data=(0,)))
        else:
            ops.append(op._replace(addr=tuple(index[j] for j in op.addr)))
        index[i] = len(ops) - 1
    return _with_ops(comb, ops, [index[i] for i in comb.out_idxs])


def _fuse_adders(comb: Any) -> Any:
    """Merge the constant adders of a traced graph, pair adders to ternary adders, drop unused
    operations and count cost and delay anew."""
    ak = _import_alkaid()
    comb = ak["fuse_ternary_adders"](_merge_constant_adders(comb))
    return ak["add_surrogate"](ak["dead_code_elimin"](comb), _skip_op8_cost=True)


def _solve_adder_graph(
    weights: np.ndarray,
    idt: "BaseDataType",
    hard_dc: int,
    ternary_fuse: bool,
    search_all_decompose_dc: bool,
) -> Any:
    """Run the alkaid solver on ``y = x @ weights`` for FINN-encoded inputs of type
    ``idt`` and return the combinational adder graph (alkaid ``CombLogic``)."""
    ak = _import_alkaid()
    mw = weights.shape[0]
    # FINN encodes BIPOLAR activations as a single bit b (0 -> -1, 1 -> +1).
    # Substitute x = 2b - 1: y = x @ weights = b @ (2W) - sum(weights, axis=0).
    k, i, f = _input_kif(idt, mw)
    if idt.get_canonical_name() == "BIPOLAR":
        matrix = 2.0 * weights.astype(np.float64)
        bias = -weights.astype(np.float64).sum(axis=0)
    else:
        matrix = weights.astype(np.float64)
        bias = None

    digest = hashlib.sha256()
    for part in (
        repr((matrix.shape, int(k[0]), int(i[0]), int(hard_dc), bool(ternary_fuse))),
        repr((bool(search_all_decompose_dc), bias is not None)),
    ):
        digest.update(part.encode())
    digest.update(np.ascontiguousarray(matrix).tobytes())
    key = digest.hexdigest()
    with _solution_cache_lock:
        comb = _solution_cache.get(key)
    if comb is not None:
        return comb

    solver_options = {
        "hard_dc": int(hard_dc),
        "search_all_decompose_dc": bool(search_all_decompose_dc),
    }
    hwconf = ak["HWConfig"](1, 1, -1)
    inp = ak["FVArray"].from_kif(k, i, f, hwconf, 0.0, solver_options)
    out = inp @ matrix.astype(np.float32)
    if bias is not None:
        out = out + bias
    comb = ak["trace"](inp, out)
    if ternary_fuse:
        comb = _fuse_adders(comb)
    with _solution_cache_lock:
        while len(_solution_cache) >= DA_SOLUTION_CACHE_SIZE:
            _solution_cache.pop(next(iter(_solution_cache)))
        _solution_cache[key] = comb
    return comb


def _padded_precision(precisions: Iterable[tuple[bool, int, int]]) -> tuple[bool, int, int]:
    """Element-wise maximum of (signed, integer bits, fractional bits), mirroring
    alkaid's io wrapper slot layout."""
    arr = np.array([(int(p[0]), int(p[1]), int(p[2])) for p in precisions], dtype=int)
    k, i, f = arr.max(axis=0)
    return bool(k), int(i), int(f)


def pack_input_beat(x: np.ndarray, slot_width: int) -> int:
    """Pack one FINN-encoded input vector into the core's ``model_inp`` word
    (element 0 at the LSB, two's complement per slot)."""
    mask = (1 << slot_width) - 1
    word = 0
    for idx, val in enumerate(np.asarray(x).ravel()):
        word |= (int(val) & mask) << (idx * slot_width)
    return word


def unpack_output_beat(
    word: int, mh: int, slot_width: int, signed: bool, shift_left: int
) -> np.ndarray:
    """Unpack the core's ``model_out`` word into ``mh`` integer outputs, applying
    the sign interpretation and the left shift of the FINN-side glue."""
    out = np.zeros(mh, dtype=np.int64)
    mask = (1 << slot_width) - 1
    for pe in range(mh):
        v = (word >> (pe * slot_width)) & mask
        if signed and slot_width > 0 and (v >> (slot_width - 1)) & 1:
            v -= 1 << slot_width
        out[pe] = v << shift_left
    return out


def build_da_core(
    weights: np.ndarray,
    idt: "BaseDataType",
    wdt: "BaseDataType",
    odt: "BaseDataType",
    top_name: str,
    hard_dc: int = 2,
    latency_cutoff: float = 0.0,
    clk_ns: float | None = None,
    ternary_fuse: bool = True,
    search_all_decompose_dc: bool = True,
) -> DACore:
    """Compile the constant matrix ``weights`` (shape ``(MW, MH)``, FINN initializer
    layout, ``y = x @ weights``) into a pipelined adder graph.

    Args:
        weights: weight matrix as stored in the ONNX initializer (BIPOLAR weights as +-1).
        idt: FINN datatype of the activations (integer types incl. BIPOLAR/BINARY).
        wdt: FINN datatype of the weights (integer types, at most 24 bits).
        odt: FINN datatype of the accumulator/output stream (``ACCU_WIDTH``).
        top_name: node-unique base name for all generated modules.
        hard_dc: alkaid depth constraint for the adder trees (-1: unconstrained).
        latency_cutoff: per-stage surrogate latency budget; 0 derives it from ``clk_ns``.
        clk_ns: target clock period, used when ``latency_cutoff`` is 0.
        ternary_fuse: fuse adder pairs into three-input adders (alkaid default flow).
        search_all_decompose_dc: alkaid solver option (exhaustive decomposition search).
    """
    _import_alkaid()  # fail early with an actionable error

    weights = np.asarray(weights)
    _require(
        weights.ndim == 2,
        f"{top_name}: weight matrix must be 2-dimensional, got shape {weights.shape}.",
    )
    mw, mh = weights.shape
    _require(mw > 0 and mh > 0, f"{top_name}: empty weight matrix {weights.shape}.")
    _require(
        idt.is_integer() and wdt.is_integer() and odt.is_integer(),
        f"{top_name}: the distributed-arithmetic MVAU supports integer datatypes only "
        f"(got idt={idt.name}, wdt={wdt.name}, odt={odt.name}).",
    )
    _require(
        wdt.bitwidth() <= DA_MAX_WEIGHT_BITS,
        f"{top_name}: weights wider than {DA_MAX_WEIGHT_BITS} bits are not supported "
        f"(got {wdt.name}).",
    )
    _require(
        np.all(np.isfinite(weights)) and np.array_equal(weights, np.round(weights)),
        f"{top_name}: weight matrix contains non-integer values.",
    )
    _require(
        bool(np.vectorize(wdt.allowed)(weights).all()),
        f"{top_name}: weight matrix contains values outside of {wdt.name}.",
    )
    _require(
        bool(np.any(weights != 0)),
        f"{top_name}: the weight matrix is all-zero; a constant-weight compute core "
        "for it would have no inputs and no outputs. Remove the layer instead.",
    )
    _require(
        hard_dc != 0,
        f"{top_name}: da_hard_dc must be -1 (unconstrained) or a positive depth.",
    )

    if latency_cutoff <= 0:
        _require(
            clk_ns is not None,
            f"{top_name}: either latency_cutoff or clk_ns must be given.",
        )
        latency_cutoff = latency_cutoff_from_clk(clk_ns)

    comb = _solve_adder_graph(weights, idt, hard_dc, ternary_fuse, search_all_decompose_dc)
    return _emit_core(comb, top_name, latency_cutoff, idt, odt, mw, mh)


def adder_graph_luts(comb: Any) -> float:
    """Estimate the LUTs of a solved graph from the widths of its adders.

    An adder counts the bits from the first position where two operands overlap up to its
    result, with the LUTs per bit of :data:`FUSED_LUT_PER_BIT`, a comparison with a threshold
    those of :data:`FUSED_LUT_PER_COMPARED_BIT`. Everything else in the graph is absorbed by
    the adders around it.
    """
    from alkaid.codegen.rtl.verilog.ternary import ternary_layout

    kifs = [op.qint.kif for op in comb.ops]
    widths = [int(sum(kif)) for kif in kifs]
    comparisons = _comparisons(comb)
    luts = 0.0
    for i, (op, references) in enumerate(zip(comb.ops, comb.ref_count, strict=True)):
        if references == 0 or op.opcode not in (0, 1, 4, 11):
            continue
        if op.opcode == 11:
            operands = 3
            pads = sorted(term.pad for term in ternary_layout(comb, i, kifs, widths).terms)
            bits = max(1, widths[i] - pads[1])
        else:
            operands = 2
            a = op.addr[0]
            if op.opcode == 4:
                value, fractional = op.data
                width, shift = int(abs(value)).bit_length(), kifs[a][2] - fractional
            else:
                b = op.addr[1]
                width, shift = widths[b], op.data[0] + kifs[a][2] - kifs[b][2]
            top = max(widths[a] + max(-shift, 0), width + max(shift, 0))
            bits = max(0, min(top - abs(shift), widths[i]))
        if i in comparisons:
            luts += bits * FUSED_LUT_PER_COMPARED_BIT
        else:
            steps = FUSED_LUT_PER_BIT[operands]
            luts += bits * next(per_bit for widest, per_bit in steps if bits <= widest)
    return float(luts)


def _with_constant_adder_delay(comb: Any) -> Any:
    """Return ``comb`` with the delay of its constant adders and negations counted.

    alkaid takes the addition of a constant and a negation to be absorbed by the logic around
    them and gives them no delay. The offset of an activation that is built as a shift with
    saturation is a carry chain of its own, though: it follows the last adder of the matrix
    product, and the saturation needs its carry out. Without its delay, both adders and the
    saturation end up in one pipeline stage, too much for clock targets around 2 ns. Only the
    delays change, they decide where the pipeline registers go.
    """
    from alkaid.trace.passes.surrogate import cost_cadd, cost_lat_add

    n_carry = comb.carry_size % 65535
    ops: list[Any] = []
    for op in comb.ops:
        before = max((comb.ops[j].latency for j in op.input_ids), default=0.0)
        delay = op.latency - before
        if op.opcode == -2 or (op.opcode == 4 and cost_cadd(op.qint, op.data[0], op.data[1]) > 0):
            delay = max(delay, cost_lat_add(op.qint, op.qint, 0, 1, n_carry)[1])
        after = max((ops[j].latency for j in op.input_ids), default=0.0)
        ops.append(op._replace(latency=after + delay))
    return _with_ops(comb, ops, comb.out_idxs)


def _emit_core(
    comb: Any,
    top_name: str,
    latency_cutoff: float,
    idt: "BaseDataType",
    odt: "BaseDataType",
    mw: int,
    mh: int,
    out_frac: int = 0,
) -> DACore:
    """Pipeline a solved combinational graph from ``mw`` FINN-encoded inputs of type ``idt``
    to ``mh`` outputs ``y``, delivered as the integers ``y * 2**out_frac`` that fit ``odt``,
    generate its Verilog with node-unique module names and return it as a :class:`DACore`."""
    ak = _import_alkaid()
    opcodes = {op.opcode for op in comb.ops}
    _require(
        7 not in opcodes,
        f"{top_name}: alkaid emitted a variable multiplier, which must not happen "
        "for constant weights.",
    )

    # --- pipelining and codegen ---------------------------------------------
    fsm = ak["to_pipeline"](
        _with_constant_adder_delay(comb), latency_cutoff=float(latency_cutoff), verbose=False
    )
    codes = ak["fsm_logic_gen"](fsm, top_name, print_latency=False)
    wrapper_name = f"{top_name}_wrapper"
    codes[wrapper_name] = ak["generate_io_wrapper"](fsm, top_name)

    inp_sig = fsm.inp_signals
    out_sig = fsm.out_signals
    _require(
        len(inp_sig) == 1 and len(out_sig) == 1,
        f"{top_name}: unexpected alkaid FSM interface {inp_sig}/{out_sig}.",
    )
    inp_sig, out_sig = inp_sig[0], out_sig[0]
    assert inp_sig.size == mw and out_sig.size == mh, "alkaid changed the vector sizes"
    assert out_sig.schedule is not None
    latency_cycles = int(out_sig.schedule.bias)
    n_stages = len(fsm.logic)

    ki, ii, fi = _padded_precision(inp_sig.precisions)
    inp_slot_width = int(ki) + ii + fi
    act_width = idt.bitwidth()
    _require(
        inp_slot_width == act_width,
        f"{top_name}: input slot width {inp_slot_width} does not match the activation "
        f"width {act_width} of {idt.name}; this indicates a datatype mapping bug.",
    )
    ko, io, fo = _padded_precision(out_sig.precisions)
    _require(
        fo <= out_frac,
        f"{top_name}: alkaid produced {fo} fractional output bits, more than the {out_frac} "
        "of the output datatype; this indicates a datatype mapping bug.",
    )
    out_slot_width = int(ko) + io + fo
    out_shift_left = out_frac - fo
    accu_width = odt.bitwidth()
    _require(
        not (ko and not odt.signed()),
        f"{top_name}: outputs can be negative but the accumulator datatype {odt.name} "
        "is unsigned.",
    )
    needed_width = io + out_frac + max(int(ko), int(odt.signed()))
    _require(
        needed_width <= accu_width,
        f"{top_name}: the exact output range needs {needed_width} bits but the "
        f"accumulator datatype is {odt.name} ({accu_width} bits). Run "
        "MinimizeAccumulatorWidth or check the datatype annotations.",
    )

    # --- make all module names node-unique ----------------------------------
    used_primitives = [
        p
        for p in DA_PRIMITIVE_MODULES
        if re.search(rf"(?<![\w$]){p}\s*#\s*\(", "\n".join(codes.values()))
    ]
    src_dir = _primitive_source_dir()
    for p in used_primitives:
        codes[p] = (Path(src_dir) / f"{p}.v").read_text()
    prefix = f"{top_name}_"
    to_rename = [
        n for text in codes.values() for n in module_names_in(text) if not n.startswith(top_name)
    ]
    files = {}
    for name, text in codes.items():
        new_text = prefix_module_names(text, prefix, to_rename)
        new_name = name if name.startswith(top_name) else prefix + name
        files[f"{new_name}.v"] = new_text
    for text in files.values():
        for n in module_names_in(text):
            assert n.startswith(top_name), f"module {n} escaped prefixing"
    version = alkaid_version()
    copied = {f"{prefix}{p}.v": p for p in used_primitives}
    for fname, p in copied.items():
        files[fname] = _primitive_header(p, prefix, version) + files[fname]
    notice = alkaid_notice(top_name, copied, version) if copied else ""

    n_adders = sum(op.opcode in (0, 1, 4, 11) for op in comb.ops)

    def golden(x: np.ndarray) -> np.ndarray:
        """Evaluate the adder graph on integer inputs of shape ``(N, MW)``."""
        x = np.asarray(x, dtype=np.float64).reshape(-1, mw)
        return np.asarray(comb.predict(x), dtype=np.float64).reshape(-1, mh)

    return DACore(
        top_name=top_name,
        wrapper_name=wrapper_name,
        files=files,
        latency_cycles=latency_cycles,
        n_stages=n_stages,
        mw=mw,
        mh=mh,
        inp_slot_width=inp_slot_width,
        core_inp_width=mw * inp_slot_width,
        out_slot_width=out_slot_width,
        out_signed=bool(ko),
        out_shift_left=out_shift_left,
        core_out_width=mh * out_slot_width,
        cost=float(comb.cost),
        luts=adder_graph_luts(comb),
        adders=int(n_adders),
        depth=float(comb.latency[1]),
        latency_cutoff=float(latency_cutoff),
        golden=golden,
        comb=comb,
        notice=notice,
    )


def da_cost_estimate(
    weights: np.ndarray, idt: "BaseDataType", hard_dc: int = 2, ternary_fuse: bool = True
) -> dict:
    """Run only the alkaid solver (no Verilog) and return the cost figures.
    Used by the microbenchmark DUT to log the DA numbers next to HLS builds."""
    comb = _solve_adder_graph(np.asarray(weights), idt, hard_dc, ternary_fuse, True)
    return {
        "da_cost": float(comb.cost),
        "da_adders": int(sum(op.opcode in (0, 1, 4, 11) for op in comb.ops)),
        "da_depth": float(comb.latency[1]),
        "da_ops": len(comb.ops),
    }


# ---------------------------------------------------------------------------
# Fused cores: a chain of unrolled layers as one adder graph
# ---------------------------------------------------------------------------
FUSED_ACT_MODES = ("auto", "compare")
"""How the threshold layers of a fused core are built. ``auto``: as a shift with
saturation where the thresholds allow it, see :func:`threshold_shifts`, else as
comparators; ``compare``: always as comparators."""


@dataclass
class FusedLayer:
    """One layer of a chain of unrolled layers that :func:`build_fused_core` fuses."""

    kind: str
    """``matmul`` (``y = x @ params``), ``threshold`` (``y = number of thresholds in
    params that x reaches + act_val``, per channel) or ``add`` (``y = x + params``)."""
    params: np.ndarray
    """Weights ``(MW, MH)`` of a matmul, thresholds ``(channels or 1, steps)`` of a threshold
    layer, constants ``(channels or 1,)`` of an add."""
    act_val: int = 0
    """Threshold layer: the offset added to the number of thresholds reached."""
    odt: "BaseDataType | None" = None
    """Threshold layer: its output datatype. ``BIPOLAR`` stands for ``2 * y - 1``."""


def threshold_shifts(thresholds: np.ndarray) -> np.ndarray | None:
    """Return the exponents ``s`` per channel if the integer thresholds of every channel are
    ``t0 + j * 2**s`` for ``j < 2**b - 1``, else None.

    The number of thresholds that an integer ``x`` reaches is then
    ``clip(floor((x - t0 + 2**s) / 2**s), 0, 2**b - 1)``: an adder for the offset, a shift
    and a saturation to ``b`` bits instead of ``2**b - 1`` comparators and their encoding.
    Quantized activations with a power-of-two scale give such thresholds.
    """
    thresholds = np.asarray(thresholds, dtype=np.float64)
    steps = thresholds.shape[-1]
    if steps < 3 or steps & (steps + 1) or not np.all(np.isfinite(thresholds)):
        return None
    step = np.diff(np.ceil(thresholds), axis=-1)
    if not np.all(step == step[..., :1]) or not np.all(step[..., 0] > 0):
        return None
    exponent = np.log2(step[..., 0])
    if not np.all(exponent == np.round(exponent)):
        return None
    return exponent.astype(int)


def _trace_threshold(x: Any, layer: FusedLayer, act_mode: str) -> tuple:
    """Trace a threshold layer on the traced integer vector ``x``; return the number of
    thresholds reached per channel and how it was built."""
    channels = x.shape[0]
    thresholds = np.ceil(
        np.broadcast_to(
            np.asarray(layer.params, dtype=np.float64), (channels, layer.params.shape[-1])
        )
    )
    steps = thresholds.shape[1]
    bits = steps.bit_length()
    shifts = threshold_shifts(thresholds) if act_mode == "auto" else None
    if shifts is not None:
        scale = 2.0**shifts
        count = ((x + (scale - thresholds[:, 0])) * (1.0 / scale)).quantize(
            k=np.zeros(channels, dtype=int),
            i=np.full(channels, bits),
            f=np.zeros(channels, dtype=int),
            overflow_mode="SAT",
            round_mode="TRN",
        )
        return count, "shift"
    reached = [None] + [x >= thresholds[:, j] for j in range(steps)]  # at least j reached
    if steps == 2**bits - 1:
        # thermometer code to binary: bit k is set if the count lies in [m * 2**k, (m+1) * 2**k)
        # for an odd m
        count = None
        for k in range(bits):
            bit, m = None, 1
            while m * 2**k <= steps:
                upper = (m + 1) * 2**k
                term = (
                    reached[m * 2**k] & ~reached[upper] if upper <= steps else reached[m * 2**k]
                )
                bit = term if bit is None else bit | term
                m += 2
            count = bit if count is None else count | (bit * float(2**k))
    else:
        count = reached[1]
        for j in range(2, steps + 1):
            count = count + reached[j]
    return count, "compare"


def _solve_fused(
    layers: list[FusedLayer],
    idt: "BaseDataType",
    mw: int,
    hard_dc: int,
    ternary_fuse: bool,
    search_all_decompose_dc: bool,
    act_mode: str,
) -> tuple[Any, list[str]]:
    """Trace a chain of layers on ``mw`` FINN-encoded inputs of type ``idt`` into one
    combinational graph; return it and how every threshold layer was built."""
    ak = _import_alkaid()
    digest = hashlib.sha256()
    digest.update(
        repr(
            ("fused", mw, idt.name, hard_dc, ternary_fuse, search_all_decompose_dc, act_mode)
        ).encode()
    )
    for layer in layers:
        digest.update(
            repr(
                (
                    layer.kind,
                    layer.params.shape,
                    layer.act_val,
                    None if layer.odt is None else layer.odt.name,
                )
            ).encode()
        )
        digest.update(np.ascontiguousarray(layer.params, dtype=np.float64).tobytes())
    key = digest.hexdigest()
    with _solution_cache_lock:
        cached = _solution_cache.get(key)
    if cached is not None:
        return cached

    k, i, f = _input_kif(idt, mw)
    solver_options = {
        "hard_dc": int(hard_dc),
        "search_all_decompose_dc": bool(search_all_decompose_dc),
    }
    inp = ak["FVArray"].from_kif(k, i, f, ak["HWConfig"](1, 1, -1), 0.0, solver_options)
    x, bipolar, modes = inp, idt.get_canonical_name() == "BIPOLAR", []
    for pos, layer in enumerate(layers):
        last = pos == len(layers) - 1
        if layer.kind == "matmul":
            weights = np.asarray(layer.params, dtype=np.float64)
            if bipolar:
                # a BIPOLAR element travels as a bit b and stands for 2b - 1
                x = x @ (2.0 * weights).astype(np.float32) - weights.sum(axis=0)
            else:
                x = x @ weights.astype(np.float32)
            bipolar = False
        elif layer.kind == "add":
            if bipolar:
                x, bipolar = x * 2.0 - 1.0, False
            x = x + np.broadcast_to(np.asarray(layer.params, dtype=np.float64), x.shape)
        else:
            if bipolar:
                x = x * 2.0 - 1.0
            x, mode = _trace_threshold(x, layer, act_mode)
            modes.append(mode)
            bipolar = layer.odt is not None and layer.odt.get_canonical_name() == "BIPOLAR"
            if layer.act_val and not bipolar:
                x = x + float(layer.act_val)
            if bipolar and not last:
                x, bipolar = x * 2.0 - 1.0, False
    comb = ak["trace"](inp, x)
    comb = _fuse_adders(comb) if ternary_fuse else ak["dead_code_elimin"](comb)
    with _solution_cache_lock:
        while len(_solution_cache) >= DA_SOLUTION_CACHE_SIZE:
            _solution_cache.pop(next(iter(_solution_cache)))
        _solution_cache[key] = (comb, modes)
    return comb, modes


def _check_fused_layers(layers: list[FusedLayer], mw: int, top_name: str) -> None:
    """Raise a FINNUserError if the chain of layers cannot be fused."""
    _require(len(layers) > 0, f"{top_name}: nothing to fuse.")
    width = mw
    for pos, layer in enumerate(layers):
        params = np.asarray(layer.params)
        _require(
            np.all(np.isfinite(params)),
            f"{top_name}: layer {pos} has parameters that are not finite.",
        )
        if layer.kind == "matmul":
            _require(
                params.ndim == 2 and params.shape[0] == width,
                f"{top_name}: layer {pos} expects {params.shape[0]} inputs, gets {width}.",
            )
            _require(
                np.array_equal(params, np.round(params))
                and np.abs(params).max(initial=0) < 2**DA_MAX_WEIGHT_BITS,
                f"{top_name}: layer {pos} needs integer weights of at most "
                f"{DA_MAX_WEIGHT_BITS} bits.",
            )
            width = params.shape[1]
        elif layer.kind == "threshold":
            _require(
                params.ndim == 2 and params.shape[0] in (1, width) and params.shape[1] > 0,
                f"{top_name}: layer {pos} has thresholds of shape {params.shape} for {width} "
                "channels.",
            )
        elif layer.kind == "add":
            _require(
                params.shape in ((1,), (width,)) and np.array_equal(params, np.round(params)),
                f"{top_name}: layer {pos} needs an integer constant per channel, got shape "
                f"{params.shape} for {width} channels.",
            )
        else:
            raise FINNUserError(f"{top_name}: layer {pos} is of unknown kind {layer.kind}.")


def build_fused_core(
    layers: list[FusedLayer],
    idt: "BaseDataType",
    odt: "BaseDataType",
    mw: int,
    top_name: str,
    hard_dc: int = 2,
    latency_cutoff: float = 0.0,
    clk_ns: float | None = None,
    ternary_fuse: bool = True,
    search_all_decompose_dc: bool = True,
    act_mode: str = "auto",
) -> DACore:
    """Compile a chain of unrolled layers into one pipelined adder graph.

    The layers are traced into one graph, so that the solver shares subexpressions across
    them and the pipeline registers go wherever the clock target needs them instead of
    behind every layer, and no stream, FIFO or flow control is left between the layers. A
    threshold layer becomes a shift with saturation where its thresholds allow it
    (:func:`threshold_shifts`), else comparators whose thermometer code is turned into the
    binary count by logic. Logic that does not reach an output is removed.

    Args:
        layers: the chain, starting at the input of the fused node.
        idt: FINN datatype of the inputs (BIPOLAR travels as a bit).
        odt: FINN datatype of the outputs (BIPOLAR travels as a bit).
        mw: number of inputs.
        top_name: node-unique base name for all generated modules.
        hard_dc: alkaid depth constraint for the adder trees (-1: unconstrained).
        latency_cutoff: per-stage surrogate latency budget; 0 derives it from ``clk_ns``.
        clk_ns: target clock period, used when ``latency_cutoff`` is 0.
        ternary_fuse: fuse adder pairs into three-input adders (alkaid default flow).
        search_all_decompose_dc: alkaid solver option (exhaustive decomposition search).
        act_mode: one of :data:`FUSED_ACT_MODES`.
    """
    _import_alkaid()  # fail early with an actionable error
    _require(act_mode in FUSED_ACT_MODES, f"{top_name}: unknown act_mode {act_mode}.")
    _require(idt.is_integer(), f"{top_name}: the inputs must be integers, got {idt.name}.")
    _check_fused_layers(layers, mw, top_name)
    if latency_cutoff <= 0:
        _require(clk_ns is not None, f"{top_name}: either latency_cutoff or clk_ns must be given.")
        latency_cutoff = latency_cutoff_from_clk(clk_ns, fused=True)
    comb, modes = _solve_fused(
        layers, idt, mw, hard_dc, ternary_fuse, search_all_decompose_dc, act_mode
    )
    from qonnx.core.datatype import DataType

    # a BIPOLAR output travels as a bit, as the encoding of 2b - 1
    out_dt = DataType["BINARY"] if odt.get_canonical_name() == "BIPOLAR" else odt
    mh = int(np.asarray(comb.predict(np.zeros((1, mw)))).size)
    core = _emit_core(comb, top_name, latency_cutoff, idt, out_dt, mw, mh)
    core.act_modes = modes
    return core


def fused_cost_estimate(
    layers: list[FusedLayer],
    idt: "BaseDataType",
    mw: int,
    hard_dc: int = 2,
    ternary_fuse: bool = True,
    act_mode: str = "auto",
) -> dict:
    """Run only the solver on a chain of layers (no Verilog) and return the cost figures."""
    _check_fused_layers(layers, mw, "fused core")
    comb, modes = _solve_fused(layers, idt, mw, hard_dc, ternary_fuse, True, act_mode)
    return {
        "da_cost": float(comb.cost),
        "da_luts": adder_graph_luts(comb),
        "da_adders": int(sum(op.opcode in (0, 1, 4, 11) for op in comb.ops)),
        "da_depth": float(comb.latency[1]),
        "da_ops": len(comb.ops),
        "act_modes": modes,
    }


# ---------------------------------------------------------------------------
# Programs traced by alkaid, e.g. from an HGQ model
# ---------------------------------------------------------------------------
def program_to_string(comb: Any) -> str:
    """Return an alkaid ``CombLogic`` program as text for a node attribute (base64 of its
    compressed file)."""
    import base64
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "program"
        comb.save(path)
        return base64.b64encode(path.read_bytes()).decode("ascii")


def program_from_string(text: str) -> Any:
    """Return the alkaid ``CombLogic`` program of :func:`program_to_string`."""
    import base64
    import tempfile

    from alkaid.types import CombLogic

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "program"
        path.write_bytes(base64.b64decode(text))
        return CombLogic.load(path)


def program_formats(comb: Any) -> tuple[tuple[bool, int, int], tuple[bool, int, int]]:
    """Return the common fixed-point format ``(signed, integer bits, fractional bits)`` of the
    inputs and of the outputs of a program, as its io wrapper packs them: input ``x`` travels
    as the integer ``x * 2**f`` in a slot of ``signed + i + f`` bits, output ``y`` likewise."""
    inp = _padded_precision(tuple(int(v) for v in kif) for kif in np.asarray(comb.inp_kifs).T)
    out = _padded_precision(tuple(int(v) for v in kif) for kif in np.asarray(comb.out_kifs).T)
    return inp, out


def build_program_core(
    program: Any,
    idt: "BaseDataType",
    odt: "BaseDataType",
    top_name: str,
    out_frac: int,
    latency_cutoff: float = 0.0,
    clk_ns: float | None = None,
    ternary_fuse: bool = True,
) -> DACore:
    """Pipeline a program traced by alkaid (``CombLogic``) and generate its Verilog.

    Args:
        program: the traced program, solved already (e.g. by ``alkaid.converter.trace_model``).
        idt: FINN datatype of the inputs as integers ``x * 2**in_frac`` (see
            :func:`program_formats`).
        odt: FINN datatype of the outputs as integers ``y * 2**out_frac``.
        top_name: node-unique base name for all generated modules.
        out_frac: fractional bits of the outputs.
        latency_cutoff: per-stage surrogate latency budget; 0 derives it from ``clk_ns``.
        clk_ns: target clock period, used when ``latency_cutoff`` is 0.
        ternary_fuse: fuse adder pairs into three-input adders (alkaid default flow).
    """
    ak = _import_alkaid()
    if latency_cutoff <= 0:
        _require(clk_ns is not None, f"{top_name}: either latency_cutoff or clk_ns must be given.")
        latency_cutoff = latency_cutoff_from_clk(clk_ns, fused=True)
    comb = ak["dead_code_elimin"](program)
    if ternary_fuse:
        comb = _fuse_adders(comb)
    mw, mh = (int(v) for v in comb.shape)
    return _emit_core(comb, top_name, latency_cutoff, idt, odt, mw, mh, out_frac)

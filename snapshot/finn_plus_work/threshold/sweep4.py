"""From which sparsity on do the sparse variants of a single MVAU pay off?

For a weight matrix of a given size, bit width and sparsity, and a throughput target given as
cycles per input vector, the flow of step_target_fps_parallelization is replayed on a single
layer: dense folding (SetFolding), folded sparse core (SF-CSR, with regrouped rows) and the
layer fully unrolled into the DA core. All figures are the resource estimates the flow
itself decides on, as LUT equivalents (LUT + 288 per RAMB18).

One JSON line per point is printed.
usage: sweep.py MW MH WBITS [--impl hls|rtl|auto] [--pattern random|balanced] [--seed N]
"""
import sys
import json
import math
import time
import numpy as np
from qonnx.core.datatype import DataType
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.infer_datatypes import InferDataTypes

from finn.transformation.fpgadataflow.minimize_accumulator_width import MinimizeAccumulatorWidth
from finn.transformation.fpgadataflow.minimize_weight_bit_width import MinimizeWeightBitWidth
from finn.transformation.fpgadataflow.set_folding import SetFolding
from finn.transformation.fpgadataflow.specialize_layers import (
    SpecializeDAMVAU,
    SpecializeLayers,
    SpecializeSparseMVAU,
    lut_equivalents,
)
from finn.util.sfcsr import sfcsr_group_beats
from tests.fpgadataflow.test_fpgadataflow_mvau import make_single_fclayer_modelwrapper

PART = "xczu7ev-ffvc1156-2-e"
CLK = 5.0
WWIDTH_MAX = 36
SPARSITIES = (0.0, 0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99)
BUDGETS = (1, 4, 16, 64, 256, 1024, 4096, 16384, 65536)
DA_MAX_NONZEROS = 70000
DA_TIMEOUT = 90


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def make_weights(mw, mh, wbits, sparsity, seed, pattern):
    """Gaussian weights, pruned by magnitude, the survivors quantized to wbits.

    random: the smallest magnitudes of the whole matrix are pruned (unstructured)
    balanced: the smallest magnitudes of every row (output) are pruned: all rows keep the
              same number of weights
    """
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((mw, mh))
    if pattern == "dead40":
        # as in the pruned example networks: 40 % of the outputs have no weight at all, the
        # others differ moderately in their number of weights
        scale = rng.lognormal(0, 0.3, size=mh)
        scale[rng.permutation(mh)[: round(0.4 * mh)]] = 0
        g = g * scale
    mag = np.abs(g)
    if pattern == "balanced":
        keep = max(1, round((1 - sparsity) * mw))
        order = np.argsort(-mag, axis=0)
        mask = np.zeros_like(mag, dtype=bool)
        np.put_along_axis(mask, order[:keep], True, axis=0)
    else:
        k = round(sparsity * g.size)
        mask = mag > (np.sort(mag, axis=None)[k - 1] if k > 0 else -1)
    qmax = 2 ** (wbits - 1) - 1
    q = np.round(g / mag.max() * qmax)
    q = np.where(q == 0, np.sign(g), q)
    q = (q * mask).astype(np.float32)
    # the full range is used: the data type is not narrowed by an unlucky draw
    i = np.unravel_index(np.argmax(mag), mag.shape)
    q[i] = qmax * np.sign(g[i])
    return q


def make_layer(weights, wbits, impl):
    mw, mh = weights.shape
    model = make_single_fclayer_modelwrapper(
        weights, 1, 1, DataType[f"INT{wbits}"], DataType[f"UINT{wbits}"], DataType["INT32"],
        None, None,
    )
    inst = getCustomOp(model.graph.node[0])
    if impl != "auto":
        inst.set_nodeattr("preferred_impl_style", impl)
    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(MinimizeAccumulatorWidth())
    model = model.transform(InferDataTypes())
    return model.transform(SpecializeLayers(PART))


def resources(inst):
    """The resources with the weight memory in block RAM or in distributed RAM, whichever is
    estimated cheaper: the flow can ask for either with ram_style."""
    best = None
    styles = ("auto", "distributed") if inst.get_nodeattr("mem_mode") == "internal_decoupled" else ("auto",)
    for style in styles:
        inst.set_nodeattr("ram_style", style)
        r = inst.node_res_estimation(PART)
        cand = {
            "lut": float(r["LUT"]),
            "bram": float(r["BRAM_18K"]),
            "dsp": float(r["DSP"]),
            "eq": float(lut_equivalents(r)),
            "streams": int(inst.get_instream_width(0) + inst.get_outstream_width(0)),
            "ram": style,
        }
        if best is None or cand["eq"] < best["eq"]:
            best = cand
    inst.set_nodeattr("ram_style", "auto")
    return best


def sparse_candidates(model, budget, dense):
    """Every sparse folding within the budget: its gain in multiplier time and resources."""
    node = model.graph.node[0]
    dense_inst = getCustomOp(node)
    weights = model.get_initializer(node.input[1])
    matrix = weights.T
    rows, cols = matrix.shape
    wbits = dense_inst.get_input_datatype(1).bitwidth()
    max_simd = max(1, WWIDTH_MAX // wbits)
    dense_time = dense_inst.get_nodeattr("PE") * dense_inst.get_nodeattr("SIMD")
    dense_time *= dense_inst.calc_wmem()
    # the sparse variant of the layer, switched whatever it gains
    sparse = model.transform(SpecializeSparseMVAU(min_speedup=0))
    inst = getCustomOp(sparse.graph.node[0])
    if inst.get_nodeattr("weight_format") != "sfcsr":
        return []
    nonzeros = int(np.count_nonzero(matrix))
    out = []
    for pe in (d for d in range(1, rows + 1) if rows % d == 0):
        for simd in (d for d in range(1, min(cols, max_simd) + 1) if cols % d == 0):
            slots = pe * simd
            if max(cols // simd, rows // pe, -(-nonzeros // slots)) > budget:
                continue
            plain = int(sfcsr_group_beats(matrix, pe, simd).sum())
            regrouped = int(sfcsr_group_beats(matrix, pe, simd, True).sum())
            beats = min(plain, regrouped)
            cycles = max(cols // simd, beats)
            if cycles > budget:
                continue
            regroup = int(regrouped < plain)
            inst.set_nodeattr("PE", pe)
            inst.set_nodeattr("SIMD", simd)
            inst.set_nodeattr("sfcsr_regroup", regroup)
            inst.set_nodeattr("sfcsr_beats", beats)
            inst.set_nodeattr("sfcsr_folding", [pe, simd] + [1] * regroup)
            r = resources(inst)
            r.update(
                pe=pe, simd=simd, beats=beats, cycles=cycles, regroup=regroup,
                gain=dense_time / (slots * cycles), fill=nonzeros / (slots * beats),
                wmem_bits=beats * inst.get_instream_width(1),
            )
            out.append(r)
    return out


def pick(cands, dense, min_speedup, guard=True):
    ok = [
        c for c in cands
        if c["gain"] >= min_speedup
        and (not guard or (c["eq"] <= dense["eq"] and c["dsp"] <= dense["dsp"]))
    ]
    return min(ok, key=lambda c: (c["eq"], c["pe"] * c["simd"], c["cycles"], c["simd"]), default=None)



def solve_da(base, mh, mw):
    """The adder graph of the unrolled layer, solved in a child process with a time limit."""
    import multiprocessing as mp
    import queue

    ctx = mp.get_context("fork")
    results = ctx.Queue()

    def work():
        t0 = time.time()
        try:
            _, da_inst = SpecializeDAMVAU._da_variant(base.graph.node[0])
            da_inst.set_nodeattr("PE", mh)
            da_inst.set_nodeattr("SIMD", mw)
            da_inst.prepare_da_solution(base, CLK)
            da = resources(da_inst)
            da["solve_s"] = round(time.time() - t0, 2)
            da["cost"] = float(da_inst.get_nodeattr("da_cost"))
            da["latency"] = int(da_inst.get_nodeattr("da_latency_cycles"))
        except Exception as e:  # noqa: BLE001
            da = {"error": str(e)[:200]}
        results.put(da)

    proc = ctx.Process(target=work)
    proc.start()
    try:
        da = results.get(timeout=DA_TIMEOUT)
    except queue.Empty:
        proc.kill()
        da = {"error": "timeout"}
    proc.join()
    return da


mw, mh, wbits = (int(a) for a in sys.argv[1:4])
impl = arg("--impl", "auto")
pattern = arg("--pattern", "random")
seed = int(arg("--seed", 0))

da_gave_up = False
for sparsity in reversed([s for s in SPARSITIES if pattern != 'dead40' or s >= 0.5]):
    weights = make_weights(mw, mh, wbits, sparsity, seed, pattern)
    nonzeros = int(np.count_nonzero(weights))
    base = make_layer(weights, wbits, impl)
    # the adder graph of the unrolled layer does not depend on the budget
    da = None
    if nonzeros <= DA_MAX_NONZEROS and not da_gave_up:
        da = solve_da(base, mh, mw)
        da_gave_up = da.get("error") == "timeout"
    seen = set()
    for budget in BUDGETS:
        model = base.transform(SetFolding(budget, mvau_wwidth_max=WWIDTH_MAX))
        node = model.graph.node[0]
        inst = getCustomOp(node)
        pe, simd = inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")
        if (pe, simd) in seen:
            continue  # the same dense folding as for a smaller budget
        seen.add((pe, simd))
        dense = resources(inst)
        dense.update(pe=pe, simd=simd, cycles=int(inst.calc_wmem()), op=node.op_type)
        achieved = dense["cycles"]
        cands = sparse_candidates(model, achieved, dense) if achieved > 1 else []
        point = {
            "mw": mw, "mh": mh, "wbits": wbits, "impl": impl, "pattern": pattern, "seed": seed,
            "sparsity": sparsity, "nonzeros": nonzeros, "budget": budget,
            "dense": dense,
            "sparse_now": pick(cands, dense, 2.0),
            "sparse_ms1": pick(cands, dense, 1.0),
            "sparse_free": pick(cands, dense, 0.0, guard=False),
            "da": da,
        }
        print(json.dumps(point), flush=True)

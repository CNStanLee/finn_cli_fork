# For each MultiThreshold from ConvertRoundToThresholds: Clip bounds of its input, thresholds and the Add bias
import sys
import numpy as np
import onnx
from onnx import numpy_helper
g = onnx.load(sys.argv[1]).graph
prod = {o: n for n in g.node for o in n.output}
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
users = {}
for n in g.node:
    for i in n.input:
        users.setdefault(i, []).append(n)
def val(name):
    if name in init:
        return init[name]
    n = prod.get(name)
    if n is None:
        return None
    if n.op_type == "Constant":
        return numpy_helper.to_array(n.attribute[0].t)
    if n.op_type in ("CastLike", "Expand", "Identity"):
        return val(n.input[0])
    return None
for n in g.node:
    if n.op_type != "MultiThreshold":
        continue
    c = prod.get(n.input[0])
    lo = hi = None
    if c is not None and c.op_type == "Clip":
        lo, hi = (val(i) if i else None for i in (c.input[1:3] if len(c.input) >= 3 else (None, None)))
    t = val(n.input[1])
    add = [u for u in users.get(n.output[0], []) if u.op_type == "Add"]
    b = val([i for i in add[0].input if i != n.output[0]][0]) if add else None
    f = lambda v: None if v is None else np.round(np.ravel(v)[:2], 4).tolist() + ([f"..x{np.size(v)}"] if np.size(v) > 2 else [])
    print(f"{n.name:24s} clip [{f(lo)}, {f(hi)}] thr {f(t)}..{None if t is None else np.ravel(t)[-1]} bias {f(b)}")

"""X38 (2026-12-17, plan X13 (c)): DSPs in the cost of the choice between folded and fused layers. Estimates on run/x38-dsp, where lut_equivalents adds $DSP_IN_LUTS per DSP.
Weights: 0 (as X34), 70, 133 (LUTs per DSP of the ZU7EV; U55C 144), 288 (as a RAMB18). Same points as X34, the mix and the choice per layer (N:M only does not choose)."""
import os, re, shutil
A = "/mnt/data6/finn_plus_work/"; X = A + "ablation/x38/"
p = A + "worktrees/x38/src/finn/transformation/fpgadataflow/specialize_layers.py"; s = open(p).read()
if "DSP_IN_LUTS" not in s:
    s = s.replace("URAM_IN_LUTS = 16 * BRAM18_IN_LUTS\n", "URAM_IN_LUTS = 16 * BRAM18_IN_LUTS\nDSP_IN_LUTS = float(__import__('os').environ.get('DSP_IN_LUTS', 0))  # X38\n", 1)
    old = '        + URAM_IN_LUTS * resources.get("URAM", 0)\n'
    assert s.count(old) == 1
    s = s.replace(old, old + '        + DSP_IN_LUTS * resources.get("DSP", 0)\n'); open(p, "w").write(s)
small, large = [], []
for e in sorted(os.listdir(A + "ablation/x34")):
    m = re.match(r"est_(segment|single|mix)_(.+)@(\d+)$", e)
    if not m: continue
    for w in (0, 70, 133, 288):
        if "r18" in e and w not in (0, 133): continue
        d = X + f"w{w}/{e}"
        if not os.path.exists(d):
            os.makedirs(d)
            for f in ("build.yaml", "model_path.txt"): shutil.copy2(A + "ablation/x34/" + e + "/" + f, d)
        (large if "r18" in e else small).append(d)
open(X + "est.txt", "w").write("\n".join(small + large) + "\n"); print(len(small), "small", len(large), "ResNet-18")

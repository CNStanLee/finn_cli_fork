src = open("/mnt/data6/finn_plus_work/ablation/x31/fit6.py").read().split("for d in D:\n    c = d[\"c\"]")[0]
exec(src)
e = 1e-6
def run(name, cols, lo, hi, show=False):
    A = np.array([cols(d["c"]) for d in D], float)
    W = (weight / y)[:, None]
    c = lsq_linear(A * W, y * W[:, 0], (lo, hi)).x
    err = A @ c / y
    loo = np.empty(len(D))
    for f in set(fam):
        k = fam != f
        loo[~k] = (A @ lsq_linear(A[k] * W[k], y[k] * W[k, 0], (lo, hi)).x / y)[~k]
    by = " ".join(f"{f} {err[fam == f].min():.2f}-{err[fam == f].max():.2f}" for f in sorted(set(fam)))
    print(f"{name:40s} {np.round(c, 2)} fit {err.min():.2f}..{err.max():.2f} out {loo.min():.2f}..{loo.max():.2f} rms {np.sqrt(np.mean((loo - 1) ** 2)):.3f} | {by}")
add = lambda c: {k: c["bin"].get(k, 0) + c["const"].get(k, 0) for k in set(c["bin"]) | set(c["const"])}
Q = .15
for cut in (8, 9, 10, 11):
    run(f"bin .5/1 cmp .15 ter 3 / {cut - 1} / more", lambda c: [b(add(c), 0, 6), b(add(c), 6, 99), b(c["cmp"]), b(c["ter"], 0, 4), b(c["ter"], 4, cut), b(c["ter"], cut, 99)], [.5 - e, 1 - e, Q - e, 0, 0, 0], [.5 + e, 1 + e, Q + e, 9, 9, 9])
run("bin free, cmp .15, ter 3/8/more", lambda c: [b(add(c), 0, 6), b(add(c), 6, 99), b(c["cmp"]), b(c["ter"], 0, 4), b(c["ter"], 4, 9), b(c["ter"], 9, 99)], [0, 0, Q - e, 0, 0, 0], [9, 9, Q + e, 9, 9, 9])
for fixed in ((.5, 1., .15, .8, 1.7, 1.2), (.5, 1., .15, .8, 1.6, 1.3), (.5, 1., .15, .7, 1.6, 1.2)):
    f = np.array(fixed)
    run(f"fixed {fixed}", lambda c: [b(add(c), 0, 6), b(add(c), 6, 99), b(c["cmp"]), b(c["ter"], 0, 4), b(c["ter"], 4, 9), b(c["ter"], 9, 99)], list(f - e), list(f + e))

"""Masks of nm_sfcsr.py."""
import numpy as np


def quantize(g, mask, wbits):
    qmax = 2 ** (wbits - 1) - 1
    mag = np.abs(g)
    q = np.round(g / mag.max() * qmax)
    q = np.where(q == 0, np.sign(g), q)
    q = (q * mask).astype(np.float32)
    i = np.unravel_index(np.argmax(mag * mask), mag.shape)
    q[i] = qmax * np.sign(g[i])
    return q


def masks(mw, mh, n, m, stride, seed=0):
    """Masks of shape (MW, MH) as FINN stores weights: random, adjacent N:M, lane N:M."""
    g = np.random.default_rng(seed).standard_normal((mw, mh))
    mag = np.abs(g)
    k = round((1 - n / m) * g.size)
    random = mag > np.sort(mag, axis=None)[k - 1]

    def top(groups):
        """Keep the n largest along the last axis."""
        order = np.argsort(-groups, axis=-1)
        keep = np.zeros_like(groups, dtype=bool)
        np.put_along_axis(keep, order[..., :n], True, axis=-1)
        return keep

    # adjacent: inputs (j*m .. j*m+m-1) of an output
    adj = top(mag.T.reshape(mh, mw // m, m)).reshape(mh, mw).T
    # lane: input c = word*stride + lane; groups of m words of a lane
    sf = mw // stride
    lanes = mag.T.reshape(mh, sf // m, m, stride).transpose(0, 1, 3, 2)
    lane = top(lanes).transpose(0, 1, 3, 2).reshape(mh, mw).T
    return g, {"random": random, "adj": adj, "lane": lane}



"""PRTD plaintext numerical method."""
import numpy as np
from ._common import TDResult, _validate, _weights, _truth


def reliability_level(r, threshold, step):
    if not 0 <= threshold < 1 or step <= 0:
        raise ValueError('Invalid PRTD parameters')
    reputation_values = np.asarray(r)
    scaled_reliability = (reputation_values - threshold) / step + 1e-12
    levels = np.floor(scaled_reliability)
    nonnegative_levels = np.maximum(0, levels)
    return nonnegative_levels.astype(int)


def prtd_numeric(reports, mask, c, seed, *, block_size=None, initial_rep=None):
    """PRTD Eqs. 7,16,20,22,23, Algorithms 2–4; squared distance. A zero reliability level cannot contribute to TD. Uncovered tasks stay NaN; only selected contributors are updated."""
    x, a = _validate(reports, mask)
    m, n = x.shape
    rng = np.random.default_rng(seed)
    r = np.full(n, c['prtd_initial_rep']) if initial_rep is None else np.asarray(initial_rep, float).copy()
    if r.shape != (n,) or not np.isfinite(r).all() or np.any((r < 0) | (r > 1)):
        raise ValueError('Invalid initial reputation')
    block = int(c['prtd_block_size'] if block_size is None else block_size)
    if block < 1:
        raise ValueError('PRTD block size must be positive')
    y = np.full(m, np.nan)
    used = np.zeros_like(a)
    trace = []
    for start in range(0, m, block):
        end = min(start + block, m)
        g = reliability_level(r, c['prtd_t0'], c['prtd_tau']).astype(float)
        active = a[start:end] & (g > 0)
        used[start:end] = active
        valid = active.any(1)
        ids = start + np.flatnonzero(valid)
        entry = dict(
            start=start,
            end=end,
            reputation_before=r.tolist(),
            levels=g.tolist(),
            uncovered=int((~valid).sum())
        )
        if len(ids):
            z = x[ids]
            b = active[valid]
            seen = b.any(0)
            eps = c['eps']
            lower_bounds = np.where(b, z, np.inf).min(1)
            upper_bounds = np.where(b, z, -np.inf).max(1)
            t = rng.uniform(lower_bounds, upper_bounds)
            done = False
            for _ in range(c['max_iter']):
                squared_deviation = (z - t[:, None])**2
                observed_deviation = np.where(b, squared_deviation, 0.)
                d = observed_deviation.sum(0)
                w = _weights(g * d, seen, eps)
                nxt = np.array([_truth(row, sel, g * w) for row, sel in zip(z, b)])
                done = np.linalg.norm(nxt - t) < c['delta']
                t = nxt
                if done:
                    break
            y[ids] = t
            # Evaluate each accepted report against inferred truth. Algorithm 4
            # assigns sigmoid(g*q-1) per task; final task in block is retained.
            for row, sel, est in zip(z, b, t):
                squared_error = (row[sel] - est)**2
                q = 1 / (squared_error + c['prtd_xi'])
                q /= q.sum()
                r[sel] = 1 / (1 + np.exp(-(g[sel] * q - 1)))
            entry.update(weights=w.tolist())
        entry['reputation_after'] = r.tolist()
        trace.append(entry)
    return TDResult(y, used, trace)

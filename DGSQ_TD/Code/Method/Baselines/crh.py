"""Continuous-valued CRH. Li et al., SIGMOD 2014, doi:10.1145/2588555.2610509: Eqs. (19), (20), (22), (23), sections 2.5 and 3.1.2."""
import numpy as np
from ._common import TDResult, _validate


def initialize_truth(reports, mask):
    """Mean of available reports; uncovered tasks remain NaN."""
    x, a = _validate(reports, mask)
    counts = a.sum(axis=1)
    return np.divide(x.sum(axis=1), counts, out=np.full(len(x), np.nan),
                     where=counts > 0)


def compute_distance(reports, mask, truth, scale, absolute=True):
    """Normalized absolute (Eq. 22) or squared (Eq. 19) distance.

    Both original formulas divide by standard deviation, not variance.
    Only available reports contribute.
    """
    deviation = np.where(mask, reports - truth[:, None], 0.)
    if absolute:
        loss = np.abs(deviation)
    else:
        loss = deviation**2
    return loss / scale[:, None]


def compute_source_weights(distance, counts, eps):
    """Mean observed loss, then -log(D_i / max_j D_j).

    Section 2.5 discusses normalization by observation count; section 3.1.2
    uses maximum-distance normalization. Count normalization is applied to
    reliability estimation, not to the subsequent weighted median itself.
    Unobserved sources have zero weight. Equal losses use equal weights
    to resolve the otherwise undefined all-zero-weight case.
    """
    distance = np.asarray(distance, float)
    counts = np.asarray(counts)
    weights = np.zeros_like(distance)
    seen = counts > 0
    if seen.any():
        d = np.maximum(distance[seen] / counts[seen], eps)
        w = np.maximum(np.log(d.max()) - np.log(d), 0.)
        if not w.any():
            w = np.ones_like(w)
        weights[seen] = w
    return weights


def weighted_median(values, weights):
    """Eq. (23), strict upper-half convention for exact ties."""
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    if not len(values):
        return np.nan
    if not weights.sum() > 0:
        weights = np.ones_like(weights)
    order = np.argsort(values, kind='stable')
    v, w = values[order], weights[order]
    cumulative_weight = np.cumsum(w)
    half_weight = w.sum() / 2
    crossing_index = np.searchsorted(cumulative_weight, half_weight, side='right')
    index = min(crossing_index, len(v) - 1)
    return float(v[index])


def _truth(row, mask, weights, absolute):
    v, w = row[mask], weights[mask]
    if not len(v):
        return np.nan
    if absolute:
        return weighted_median(v, w)
    if w.sum() > 0:
        return float(np.average(v, weights=w))
    return float(v.mean())


def _settings(c):
    mode = c.get('crh_loss', 'absolute')
    eps, delta, limit = float(c['eps']), float(c['delta']), int(c['max_iter'])
    if mode not in ('absolute', 'squared') or not (eps > 0 and delta > 0 and limit >= 1):
        raise ValueError('Invalid CRH configuration')
    return mode == 'absolute', eps, delta, limit


def _scale(x, a, t, eps):
    squared_deviation = (x - t[:, None])**2
    observed_deviation = np.where(a, squared_deviation, 0.)
    mean_squared_deviation = observed_deviation.sum(1) / a.sum(1)
    scale = np.sqrt(mean_squared_deviation)
    return np.maximum(scale, eps)


def _stable(old, new, scale, w, next_w, delta):
    # Max normalization need not monotonically decrease the Eq. (5) objective.
    # Check both truth and source-weight stability instead; absolute-loss
    # median updates must actually reach the same estimate (not a nearby claim).
    return (np.max(np.abs(new - old) / scale) <= delta
            and np.max(np.abs(next_w - w)) <= delta * max(1., float(np.max(np.abs(w)))))


def _solve(x, a, history_loss, history_counts, c):
    """Estimate weights and truths for the supplied block. Historical statistics are read-only during iteration."""
    absolute, eps, delta, limit = _settings(c)
    truth = initialize_truth(x, a)
    scale = _scale(x, a, truth, eps)
    counts = history_counts + a.sum(0)

    def loss(t):
        return compute_distance(x, a, t, scale, absolute).sum(0)

    w = compute_source_weights(history_loss + loss(truth), counts, eps)
    done = False
    for _ in range(limit):
        new = np.array([_truth(row, sel, w, absolute) for row, sel in zip(x, a)])
        current_loss = loss(new)
        next_w = compute_source_weights(history_loss + current_loss, counts, eps)
        stable_truth = np.array_equal(new, truth) if absolute else True
        done = stable_truth and _stable(truth, new, scale, w, next_w, delta)
        truth, w = new, next_w
        if done:
            break
    return truth, current_loss, counts, w


def crh_batch(reports, mask, c):
    """Jointly estimate all supplied tasks."""
    x, a = _validate(reports, mask)
    _settings(c)
    m, n = x.shape
    covered = a.any(1)
    y = np.full(m, np.nan)
    trace = []
    if covered.any():
        t, loss, counts, w = _solve(
            x[covered],
            a[covered],
            np.zeros(n),
            np.zeros(n, int),
            c
        )
        y[covered] = t
        trace.append(dict(weights=w.tolist(),
                          counts=counts.tolist(), loss=loss.tolist()))
    return TDResult(y, a, trace)


def crh_online(reports, mask, c):
    """Causal CRH: source weights use only frozen historical normalized losses and current reports. No future task, GSQ answer or true label is used."""
    x, a = _validate(reports, mask)
    _settings(c)
    m, n = x.shape
    history_loss, counts = np.zeros(n), np.zeros(n, int)
    y = np.full(m, np.nan)
    trace = []
    for j in range(m):
        if not a[j].any():
            trace.append(dict(task=j + 1, covered=False, reported_ids=[]))
            continue
        t, loss, next_counts, w = _solve(x[j:j + 1], a[j:j + 1], history_loss, counts, c)
        y[j] = t[0]
        history_loss += loss
        counts = next_counts
        trace.append(dict(task=j + 1, covered=True, reported_ids=np.flatnonzero(a[j]).tolist(),
                          weights=w.tolist(),
                          counts=counts.tolist(), loss=history_loss.tolist()))
    return TDResult(y, a, trace)

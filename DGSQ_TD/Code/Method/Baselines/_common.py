"""Shared numerical helpers and result structure for current TD baselines."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class TDResult:
    estimates: np.ndarray
    used: np.ndarray
    traces: list

    @property
    def covered(self):
        return np.isfinite(self.estimates)


def _validate(reports, mask):
    x = np.asarray(reports, float)
    a = np.asarray(mask, bool)
    if x.ndim != 2 or x.shape != a.shape or min(x.shape) < 1 or not np.isfinite(x[a]).all():
        raise ValueError('Expected task x worker observations and corresponding mask')
    return np.where(a, x, 0.), a


def _weights(distance, seen, eps):
    w = np.zeros(len(seen))
    d = np.maximum(distance[seen], eps)
    if len(d) == 1:
        w[seen] = 1. # sole observed source: log ratio would be zero
    elif len(d):
        w[seen] = np.maximum(np.log(d.sum()) - np.log(d), 0.)
    return w


def _truth(row, mask, w, absolute=False):
    """Only observed entries; if one available source has zero global weight,
    or all local weights vanish, use equal weights (explicit degenerate extension)."""
    ids = np.flatnonzero(mask)
    if not len(ids):
        return np.nan
    v = row[ids]
    a = w[ids].copy()
    if not a.sum() > 0:
        a = np.ones_like(a)
    if not absolute:
        return float(np.average(v, weights=a))
    order = np.argsort(v, kind='stable')
    v = v[order]
    a = a[order]
    # Eq.23 strict upper half convention, including exact half ties.
    j = min(np.searchsorted(np.cumsum(a), a.sum() / 2, side='right'), len(v) - 1)
    return float(v[j])


def reputation(x, reference, emax, rmin):
    """Reputation from the reference error (Eqs. 4–5)."""
    observations = np.asarray(x)
    absolute_error = np.abs(observations - reference)
    normalized_error = absolute_error / emax
    preliminary_reputation = 1 - normalized_error
    return np.maximum(rmin, preliminary_reputation)

def normalize(w):
    """Normalize weights with a zero-sum fallback."""
    w = np.asarray(w, float)
    s = w.sum()
    if s > 0:
        return w / s
    return np.full(len(w), 1 / len(w))

def aggregate(x, r, c, dynamic=True):
    """Iterative reputation/error aggregation (Eqs. 1–3, 29–34; Algorithm 2)."""
    x = np.asarray(x)
    r = np.asarray(r)
    w = normalize(r)
    theta = float(w @ x)
    if not dynamic:
        return theta, w
    for _ in range(c['max_iter']):
        deviation = np.abs(x - theta)
        raw_weights = r / (deviation + c['eps'])
        nxt = normalize(raw_weights)
        new = float(nxt @ x)
        weight_change = abs(nxt - w)
        relative_change = weight_change / (w + c['eps'])
        maximum_change = np.max(relative_change)
        done = maximum_change < c['delta']
        w, theta = nxt, new
        if done:
            return theta, w
    return theta, w

def payment(weights, earnings, new_rep, c, obfuscate=True):
    """History-based GSQ settlement (Eqs. 25–28) and No-Obf control."""
    if not obfuscate:
        return float(new_rep * c['task_reward']) # explicitly assumed No-Obf control
    L = c['history_L']
    w = float(np.mean(weights[-L:]))
    earn = float(np.mean(earnings[-L:]))
    band = c['payment_band'] * w
    historical_component = (1 - c['mu']) * w
    calibration_component = c['mu'] * new_rep
    proposed_weight = historical_component + calibration_component
    lower_bound = w - band
    upper_bound = w + band
    adjusted = np.clip(proposed_weight, lower_bound, upper_bound)
    if w > 0:
        return float(earn * adjusted / w)
    return 0.

def metrics(t, y, eps):
    err = np.asarray(y) - t
    mre = float(np.mean(abs(err) / np.maximum(abs(t), eps)))
    return dict(
        MAE=float(np.mean(abs(err))),
        RMSE=float(np.sqrt(np.mean(err**2))),
        MRE=mre,
        error_rate_percent=100 * mre
    )

def auc(labels, scores):
    a = np.asarray(scores)[np.asarray(labels) == 1]
    b = np.asarray(scores)[np.asarray(labels) == 0]
    if not len(a) or not len(b):
        return float('nan')
    rank = pd.Series(np.r_[a, b]).rank(method='average').to_numpy()[:len(a)]
    rank_sum = rank.sum()
    positive_rank_offset = len(a) * (len(a) + 1) / 2
    pair_count = len(a) * len(b)
    return float((rank_sum - positive_rank_offset) / pair_count)


class GoldPool:
    def __init__(self, data, users):
        self.truth = np.asarray(data['gold_truth'], float)
        self.rows = np.asarray(data['gold_source_pool_row'], int)
        self.reports = np.asarray(data['gold_reports'], float)
        self.order = np.asarray(data['gold_order'], int)
        self.initial = int(data['initial_gold_index'])
        k = len(self.truth)
        if (self.truth.shape != (k,) or k < 2 or self.rows.shape != (k,)
                or len(np.unique(self.rows)) != k or self.reports.shape != (k, users)
                or self.order.shape != (k-1, users) or not 0 <= self.initial < k
                or not np.isfinite(self.truth).all() or not np.isfinite(self.reports).all()):
            raise ValueError('Invalid independent GSQ pool')
        expected = np.delete(np.arange(k), self.initial)
        if not np.all(np.sort(self.order, axis=0) == expected[:,None]):
            raise ValueError('GSQ order must exclude initial GSQ and contain each remaining row once per user')
        if float(data['initial_truth']) != self.truth[self.initial] or np.asarray(data['initial_reports']).shape != (users,):
            raise ValueError('Invalid initial GSQ')
        if 'source_pool_row' in data and np.intersect1d(data['source_pool_row'], self.rows).size:
            raise ValueError('Ordinary tasks overlap the GSQ pool')
        self.position = np.zeros(users, dtype=int)

    def available(self, user):
        return self.position[user] < len(self.order)

    def take(self, user):
        if not self.available(user):
            raise ValueError('GSQ pool exhausted for user')
        index = self.order[self.position[user], user]
        self.position[user] += 1
        report = self.reports[index, user]
        return float(report), float(self.truth[index]), int(self.rows[index])

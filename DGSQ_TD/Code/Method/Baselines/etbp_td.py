"""ETBP-TD period-based and native CMAB methods."""
import numpy as np
from ._common import TDResult, _validate, _truth


def recruit(
    coverage,
    rep,
    evaluations,
    initial_trusted,
    period,
    K,
    rng,
    *,
    alpha0=1.,
    alpha1=1.,
    initial_periods=5
):
    A = np.asarray(coverage, bool)
    r = np.asarray(rep, float)
    nr = np.asarray(evaluations, float)
    m, n = A.shape
    if not 1 <= K <= n or r.shape != (n,) or nr.shape != (n,) or np.any(nr < 1):
        raise ValueError('Invalid recruitment inputs')
    high = r >= .9
    unknown = (r > .4) & ~high
    selected = []
    stages = {}
    def greedy(candidates, scores, targets, limit, label):
        best = np.zeros(m)
        while len(selected) < K and limit > 0:
            remaining = [i for i in candidates if i not in selected]
            if not remaining:
                break
            gains = [np.maximum(A[:, i] * scores[i] - best, 0)[targets].sum() for i in remaining]
            j = int(np.argmax(gains))
            if gains[j] <= 0:
                break
            i = remaining[j]
            selected.append(i)
            stages[i] = label
            best = np.maximum(best, A[:, i] * scores[i])
            limit -= 1
            if np.all(best[targets] > 0):
                break
    greedy(np.flatnonzero(high), r, np.ones(m, bool), K, 'trusted')
    if selected:
        covered = A[:, selected].any(axis=1)
    else:
        covered = np.zeros(m, bool)
    kp = K - len(selected)
    score = alpha0 * r + alpha1 * A[covered].sum(axis=0) + np.sqrt((kp + 1) * np.log(nr.sum()) / nr)
    greedy(np.flatnonzero(unknown), score, ~covered, kp, 'unknown')
    def fill(ids, label, random=False):
        ids = [i for i in ids if i not in selected and A[:, i].any()]
        ids = list(rng.permutation(ids)) if random else sorted(ids, key=lambda i:-score[i])
        for i in ids[:K - len(selected)]:
            selected.append(int(i))
            stages[int(i)] = label
    if period <= initial_periods:
        fill(np.flatnonzero(high & initial_trusted), 'second_initial', True)
    fill(np.flatnonzero(unknown), 'second_unknown')
    fill(np.flatnonzero(high), 'second_trusted', True)
    return np.array(selected, dtype=int), stages


def etbp_cmab(reports, coverage, c, seed, *, K=None, initial_trusted=None):
    x = np.asarray(reports, float)
    A = np.asarray(coverage, bool)
    if x.shape != A.shape or x.ndim != 2 or not np.isfinite(x[A]).all():
        raise ValueError('Invalid reports or coverage')
    m, n = x.shape
    K = n if K is None else K
    rng = np.random.default_rng(seed)
    if initial_trusted is None:
        initial_trusted = np.zeros(n, bool)
        initial_trusted[rng.choice(
            n,
            max(1, int(np.ceil(n * c['etbp_initial_trusted_fraction']))),
            replace=False
        )] = True
    initial_trusted = np.asarray(initial_trusted, bool)
    r = np.where(initial_trusted, 1., .5)
    counts = np.ones(n, int)
    history = [r.copy()]
    y = np.full(m, np.nan)
    logs = []
    block = int(c.get('etbp_period_tasks', 10))
    h = int(c['etbp_history'])
    dmax = c['etbp_dmax']
    sigma = c['etbp_sigma']
    gamma = c.get('etbp_gamma', .5)
    beta0 = c.get('etbp_beta0', .3)
    beta1 = c.get('etbp_beta1', .4)
    if min(block, h, dmax) <= 0 or not 0 <= sigma <= 1 or not 0 <= gamma <= 1 or min(beta0, beta1) < 0:
        raise ValueError('Invalid ETBP parameters')
    for p, start in enumerate(range(0, m, block), 1):
        mask = A[start:start + block]
        obs = x[start:start + block]
        ids, stages = recruit(
            mask,
            r,
            counts,
            initial_trusted,
            p,
            K,
            rng,
            alpha0=c.get('etbp_alpha0', 1.),
            alpha1=c.get('etbp_alpha1', 1.),
            initial_periods=c.get('etbp_initial_periods', 5)
        )
        current = r.copy()
        high = current >= .9
        elig = (current > .4)
        hist = np.array(history[-h:])
        prior = gamma * np.average(hist, axis=0, weights=np.arange(1, len(hist) + 1)) + (1 - gamma) * current
        for j in range(len(mask)):
            active = ids[mask[j, ids]]
            trusted = active[high[active]]
            if len(trusted):
                use = trusted
            else:
                use = active[elig[active]]
            if len(use):
                y[start + j] = np.average(obs[j, use], weights=current[use])
            if len(trusted):
                t = y[start + j]
                benchmark = np.average(obs[j, trusted] - t, weights=current[trusted])
                z = np.abs(obs[j, active] - t - benchmark) / dmax
                verified = active if len(trusted) > 1 else active[~high[active]]
                zv = z if len(trusted) > 1 else z[~high[active]]
                r[verified] = np.clip(
                    np.where(
                        zv <= sigma,
                        prior[verified] + beta0 * (1 - zv) * (1 - r[verified]),
                        prior[verified] - beta1 * zv * r[verified]
                    ),
                    0,
                    1
                )
                counts[verified] += 1
                prior[verified] = r[verified]
            logs.append(dict(
                task=start + j + 1,
                period=p,
                recruited_ids=';'.join(map(str, ids)),
                reported_ids=';'.join(map(str, active)),
                used_ids=';'.join(map(str, use)),
                recruited=len(ids),
                reports=len(active),
                used=len(use),
                stages=str(stages)
            ))
        history.append(r.copy())
    return y, logs, r, counts


def _recency(values):
    return np.average(np.asarray(values), axis=0, weights=np.arange(1, len(values) + 1))


def etbp_periods(reports, mask, c, seed, *, native=False, cap=None, initial_trusted=None):
    """ETBP Eqs. 27–28, 31–35, Algorithm 2; optional Algorithm 1. Random-mask mode overrides native recruitment. Eq. 33 uses the magnitude of the residual difference; subtracting the same task reference from all reports cancels."""
    x, a = _validate(reports, mask)
    m, n = x.shape
    rng = np.random.default_rng(seed)
    if initial_trusted is None:
        initial_trusted = np.zeros(n, bool)
        initial_trusted[rng.choice(
            n,
            max(1, int(np.ceil(n * c['etbp_initial_trusted_fraction']))),
            replace=False
        )] = True
    init = np.asarray(initial_trusted, bool)
    if init.shape != (n,):
        raise ValueError('Invalid trusted IDs')
    r = np.where(init, 1., .5)
    history = [r.copy()]
    counts = np.ones(n, int)
    block = int(c.get('etbp_period_tasks', 10))
    h = int(c['etbp_history'])
    dmax = float(c['etbp_dmax'])
    sigma = c['etbp_sigma']
    gamma = c.get('etbp_gamma', .5)
    beta0 = c.get('etbp_beta0', .3)
    beta1 = c.get('etbp_beta1', .4)
    if min(
        block,
        h,
        dmax
    ) <= 0 or not 0 <= sigma <= 1 or not 0 <= gamma <= 1 or min(beta0, beta1) < 0:
        raise ValueError('Invalid ETBP parameters')
    y = np.full(m, np.nan)
    used = np.zeros_like(a)
    trace = []
    for period, start in enumerate(range(0, m, block), 1):
        end = min(start + block, m)
        prior = r.copy()
        high = prior >= .9
        unknown = (prior > .4) & ~high
        available = a[start:end].copy()
        stages = {}
        if native:
            selected, stages = recruit(
                available,
                prior,
                counts,
                init,
                period,
                min(n, cap or n),
                rng,
                alpha0=c.get('etbp_alpha0', 1.),
                alpha1=c.get('etbp_alpha1', 1.),
                initial_periods=c.get('etbp_initial_periods', 5)
            )
            active = np.zeros(n, bool)
            active[selected] = True
            available &= active
        hist = _recency(history[-h:])
        within = [[v] for v in prior]
        for j, obs in enumerate(available, start):
            trusted = obs & high
            eligible = trusted if trusted.any() else obs & unknown
            used[j] = eligible
            if eligible.any():
                y[j] = _truth(x[j], eligible, prior)
            if trusted.any():
                benchmark = _truth(x[j], trusted, prior)
                # Eq.33: (x_i-ref) - weighted_mean(x_trusted-ref) = x_i-benchmark.
                z = np.abs(x[j] - benchmark) / dmax
                verified = obs if trusted.sum() > 1 else obs & ~high
                for i in np.flatnonzero(verified):
                    old = within[i][-1]
                    base = gamma * hist[i] + (1 - gamma) * _recency(within[i])
                    d = z[i]
                    r[i] = np.clip(
                        base + beta0 * (1 - d) * (1 - old) if d <= sigma else base - beta1 * d * old,
                        0.,
                        1.
                    )
                    within[i].append(r[i])
                    counts[i] += 1
            trace.append(dict(task=j + 1, period=period, reported_ids=np.flatnonzero(obs).tolist(), used_ids=np.flatnonzero(eligible).tolist(), trust_before=prior.tolist(), trust_after=r.tolist(), stages={str(k):v for k, v in stages.items()}))
        history.append(r.copy())
    return TDResult(y, used, trace)

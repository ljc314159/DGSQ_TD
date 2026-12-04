"""PRBTD modules IV-B, IV-C, IV-D (Li et al. 2025; arXiv:2405.18725v2). Requires chronological, out-of-sample CFSTTN predictions."""
import numpy as np
import pandas as pd


def prbtd_quality(
    reports,
    forecasts,
    *,
    alpha=.018,
    beta=.06,
    gamma=.5,
    rho=.02,
    cache_size=5,
    tol=.001,
    max_iter=500,
    eps=1e-12
):
    """Input tables: reports(time,region,user,value); forecasts(time,region,prediction). Returns report-level quality/reputation and slot-level diagnostics. No evaluation truth input."""
    required = {'time', 'region', 'user', 'value'}
    fcols = {'time', 'region', 'prediction'}
    if not required <= set(reports) or not fcols <= set(forecasts):
        raise ValueError('Required columns missing')
    if reports.empty or reports[list(required)].isna().any().any() or forecasts[list(fcols)].isna().any().any():
        raise ValueError('Empty data or missing fields')
    if reports.duplicated(['time', 'user']).any():
        raise ValueError('Each user may submit once per time slot')
    if forecasts.duplicated(['time', 'region']).any():
        raise ValueError('Duplicate forecasts')
    if not 0 < alpha < beta < 1 or not 0 < gamma < 1 or not 0 < rho < 1 or cache_size < 1 or max_iter < 1:
        raise ValueError('Invalid PRBTD parameters')
    data = reports[list(sorted(required))].merge(
        forecasts[list(sorted(fcols))],
        on=['time', 'region'],
        how='left',
        validate='many_to_one'
    )
    if not np.isfinite(data[['value', 'prediction']].to_numpy(float)).all():
        raise ValueError('Missing or nonfinite forecast/report')
    data = data.sort_values(['time', 'region', 'user'], kind='stable')
    users = pd.Index(data.user.unique())
    rep = np.full(len(users), .5)
    cache = []
    sums = {}
    counts = {}
    out = []
    diagnostic = []
    def expected_scores(frame, r):
        # Eq. 14,16: same value at same region and slot shares the sum of reputation scores.
        score = -np.log1p(-np.clip(r[users.get_indexer(frame.user)], 0, 1 - eps))
        return frame.assign(score=score).groupby(['time', 'region', 'value'], sort=False).score.transform('sum').to_numpy()
    def normalized_features(frame):
        pred = frame.prediction.to_numpy(float)
        val = frame.value.to_numpy(float)
        circ = np.array([sums.get(n, 0.) / max(counts.get(n, 0), 1) for n in frame.region])
        a = pred * circ
        b = val - (1 + circ) * pred
        feat = np.column_stack([a, b])
        norm = np.linalg.norm(feat, axis=1)
        feature_scale = norm[:, None]
        normalized = np.divide(
            feat,
            feature_scale,
            out=np.zeros_like(feat),
            where=feature_scale > eps
        )
        return normalized
    for t, slot in data.groupby('time', sort=True):
        slot = slot.copy()
        ids = users.get_indexer(slot.user)
        # Eq. 7,10: update once per slot, not repeatedly double-counting within iterations.
        # Relative error at zero forecast is undefined; omit only that ratio from circumstance history.
        for n, region in slot.groupby('region', sort=False):
            pred = region.prediction.to_numpy(float)
            val = region.value.to_numpy(float)
            ok = np.abs(pred) > eps
            sums[n] = sums.get(n, 0.) + float(((val[ok] - pred[ok]) / pred[ok]).sum())
            counts[n] = counts.get(n, 0) + int(ok.sum())
        cache = cache[-(cache_size - 1):] if cache_size > 1 else []
        history = pd.concat(cache, ignore_index=True) if cache else slot.iloc[:0].assign(expected_score=pd.Series(dtype=float))
        current_feat = normalized_features(slot)
        hist_feat = normalized_features(history)
        sim_current = current_feat @ current_feat.T
        sim_hist = current_feat @ hist_feat.T
        historical = sim_hist @ history.expected_score.to_numpy(float)
        done = False
        for _ in range(max_iter):
            old = rep[ids].copy()
            base = expected_scores(slot, rep)
            current_similarity_score = sim_current @ base
            combined_similarity_score = current_similarity_score + historical
            Q = base + rho * combined_similarity_score
            # Eq.18 mathematically may be negative for Q<0; enforce stated quality range [0,1].
            quality = -np.expm1(-np.maximum(Q, 0))
            good = quality >= gamma
            rate = np.where(good, alpha, beta)
            scaled = np.where(good, (quality - gamma) / (1 - gamma), (quality - gamma) / gamma)
            rep[ids] = np.clip(.5 * (1 + rate * scaled + (1 - rate) * (2 * old - 1)), 0, 1)
            done = np.max(abs(rep[ids] - old)) < tol
            if done:
                break
        base = expected_scores(slot, rep)
        Q = base + rho * (sim_current @ base + historical)
        quality = -np.expm1(-np.maximum(Q, 0))
        slot['quality'] = quality
        slot['reputation'] = rep[ids]
        slot['accepted'] = quality >= gamma
        slot['expected_score'] = base
        out.append(slot)
        cache.append(slot.copy())
        diagnostic.append(dict(
            time=t,
            accepted=int(slot.accepted.sum()),
            reports=len(slot)
        ))
    return pd.concat(out, ignore_index=True), pd.DataFrame(diagnostic)


def aggregate_accepted(evaluated):
    """Mean of accepted reports; undefined (NaN) when no report passes the threshold."""
    keys = ['time', 'region']
    targets = evaluated[keys].drop_duplicates()
    y = evaluated[evaluated.accepted].groupby(keys).value.agg(estimate='mean', accepted_count='size').reset_index()
    out = targets.merge(y, on=keys, how='left')
    out['accepted_count'] = out.accepted_count.fillna(0).astype(int)
    return out


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument('--reports', required=True)
    p.add_argument('--forecasts', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    result, diag = prbtd_quality(pd.read_csv(a.reports), pd.read_csv(a.forecasts))
    result.to_csv(out / 'quality.csv', index=False)
    diag.to_csv(out / 'diagnostics.csv', index=False)
    aggregate_accepted(result).to_csv(out / 'accepted_mean_adapter.csv', index=False)

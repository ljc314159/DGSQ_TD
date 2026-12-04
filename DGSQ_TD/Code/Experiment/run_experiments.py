import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from Code.CreateData.generate import generate
from Code.CreateData.reference_data import ROOT, PARTITIONS, SPLIT_SEED, TRAIN_FRACTION, select_partition_tasks, load_gsq_pool, pool_sha256
from Code.Experiment.environment import default_user_allocation
from Code.Experiment.publication_protocols import PUBLICATION_PROTOCOLS
from Code.Method.dgsq import DGSQTD
from Code.Method.Baselines._common import metrics
from Code.Method.Baselines.crh import crh_online
from Code.Method.Baselines.prtd import prtd_numeric
from Code.Method.Baselines.etbp_td import etbp_periods


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=['intel', 'metro'])
    p.add_argument('--experiment', required=True, choices=['budget', 'td', 'ablation', 'collusion', 'noise'])
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--config', type=Path, default=ROOT/'configs/default.json')
    p.add_argument('--split', choices=PARTITIONS, default='validation')
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--tasks', type=int)
    p.add_argument('--users', type=int)
    p.add_argument('--recruit-count', type=int)
    p.add_argument('--rho', type=float)
    p.add_argument('--collusion', type=float, default=0.)
    p.add_argument('--save-logs', action='store_true')
    p.add_argument('--etbp-cmab', action='store_true')
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    for key in ('seeds', 'tasks', 'users', 'recruit_count', 'rho'):
        value = getattr(a, key)
        if value is not None:
            c[key] = value
    c['etbp_dmax'] = c['datasets'][a.dataset]['etbp_dmax']
    em = c['datasets'][a.dataset]['emax']
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    gold = load_gsq_pool(a.dataset)
    sha = pool_sha256(a.dataset)
    conditions = [(c['rho'], a.collusion)]
    if a.experiment == 'collusion':
        conditions = [(c['rho'], x) for x in c['collusion_ratios']]
    elif a.experiment == 'noise':
        conditions = [(x, a.collusion) for x in c['noise_factors']]
    for rho, collusion in conditions:
        for seed in c['seeds']:
            t, indices = select_partition_tasks(a.dataset, c['tasks'], seed, a.split)
            d = generate(t, c['users'], rho, seed, collusion, gold_pool=gold)
            d['source_pool_row'] = indices
            mask = default_user_allocation(len(t), c['users'], c['recruit_count'], seed)
            model = DGSQTD(c, em, seed)
            common = dict(dataset=a.dataset, data_split=a.split, split_seed=SPLIT_SEED,
                          train_fraction=TRAIN_FRACTION, reference_sha256=sha,
                          experiment=a.experiment, seed=seed, users=c['users'],
                          recruit_count=min(c['users'], c['recruit_count']), rho=rho,
                          collusion=collusion)

            def folder_for(method):
                prefix = str(seed)
                if len(conditions) > 1:
                    prefix = f'{rho:g}_{collusion:g}_{seed}'
                folder = a.out/'logs'/f'{prefix}_{method}'
                folder.mkdir(parents=True, exist_ok=True)
                return folder

            def save_protocol(method, result, budget_reference=None):
                s, frame, events, gsqs, q = result
                protocol = PUBLICATION_PROTOCOLS[method]
                row = dict(common, method=method, status='ok',
                           recruitment='external_uniform' if protocol.external_allocation else 'native_reputation', **s)
                if budget_reference is not None:
                    member = method != 'None'
                    row.update(budget_reference=budget_reference, equal_budget_member=member,
                               budget_matched=s['GSQ'] == (budget_reference if member else 0))
                rows.append(row)
                if a.save_logs:
                    folder = folder_for(method)
                    frame = frame.copy()
                    frame['source_pool_row'] = indices[frame.task.to_numpy(dtype=int)-1]
                    frame.to_csv(folder/'predictions.csv', index=False)
                    events.loc[events.gsq == 0, ['task', 'user']].to_csv(folder/'recruitment.csv', index=False)
                    events.to_csv(folder/'payments.csv', index=False)
                    gsqs.to_csv(folder/'gsq.csv', index=False)
                    if q is not None:
                        np.save(folder/'q.npy', q)
                        pd.DataFrame(events.attrs.get('decisions', [])).to_csv(folder/'decisions.csv', index=False)

            def run_protocol(method, **options):
                return PUBLICATION_PROTOCOLS[method].run(model, d, mask, total_slots=False, **options)

            def save_td(method, result, native=False):
                valid = result.covered & np.isfinite(t)
                s = metrics(t[valid], result.estimates[valid], c['eps']) if valid.any() else dict(MAE=np.nan, RMSE=np.nan, MRE=np.nan, error_rate_percent=np.nan)
                reported = mask if not native else np.array([[i in entry['reported_ids'] for i in range(c['users'])] for entry in result.traces], dtype=bool)
                rows.append(dict(common, method=method, status='ok', recruitment='native_cmab' if native else 'external_uniform',
                                 regular_tasks=len(t), total_tasks=len(t), GSQ=0, GSQ_proportion=0.,
                                 regular_user_reports=int(reported.sum()), used_reports=int(result.used.sum()),
                                 covered=int(valid.sum()), coverage=float(valid.mean()), **s))
                if a.save_logs:
                    folder = folder_for(method)
                    pd.DataFrame(dict(task=np.arange(1, len(t)+1), source_pool_row=indices,
                                      truth=t, estimate=result.estimates)).to_csv(folder/'predictions.csv', index=False)
                    task, user = np.nonzero(reported)
                    pd.DataFrame(dict(task=task+1, user=user)).to_csv(folder/'recruitment.csv', index=False)
                    task, user = np.nonzero(result.used)
                    pd.DataFrame(dict(task=task+1, user=user)).to_csv(folder/'used_reports.csv', index=False)
                    (folder/'traces.json').write_text(json.dumps(result.traces, indent=2))

            if a.experiment == 'budget':
                result = run_protocol('DGSQ-TD')
                budget = result[0]['GSQ']
                save_protocol('DGSQ-TD', result, budget)
                for method in ('Fixed Low', 'Fixed High', 'Random', 'CrowdDQS', 'None'):
                    options = dict(budget=0) if method == 'None' else dict(budget=budget, exact_budget=True)
                    save_protocol(method, run_protocol(method, **options), budget)
            elif a.experiment == 'td':
                x = d['reports']
                if a.etbp_cmab:
                    save_td('ETBP-TD', etbp_periods(x, np.ones_like(mask), c, seed, native=True, cap=c['recruit_count']), native=True)
                else:
                    save_protocol('DGSQ-TD', run_protocol('DGSQ-TD'))
                    save_td('CRH-Online', crh_online(x, mask, c))
                    save_td('PRTD-Batch', prtd_numeric(x, mask, c, seed, block_size=len(t)))
                    save_td('PRTD-Rolling', prtd_numeric(x, mask, c, seed))
                    save_td('ETBP-TD', etbp_periods(x, mask, c, seed))
            else:
                methods = ('DGSQ-TD', 'No-Dynamic', 'No-Obf') if a.experiment == 'ablation' else ('DGSQ-TD', 'Fixed Low', 'Fixed High', 'Random', 'CrowdDQS', 'None')
                for method in methods:
                    save_protocol(method, run_protocol(method))
    runs = pd.DataFrame(rows)
    runs.to_csv(a.out/'runs.csv', index=False)
    group = ['dataset', 'data_split', 'experiment', 'method', 'rho', 'collusion']
    numeric = [k for k in runs.select_dtypes(include='number').columns if k not in group + ['seed', 'split_seed']]
    runs.groupby(group, sort=False, dropna=False)[numeric].agg(['mean', 'std']).pipe(
        lambda frame: frame.set_axis(['_'.join(x) for x in frame.columns], axis=1)
    ).reset_index().to_csv(a.out/'summary.csv', index=False)


if __name__ == '__main__':
    main()

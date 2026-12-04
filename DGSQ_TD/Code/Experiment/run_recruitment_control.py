"""Paired recruitment control: same DGSQ-TD rules, candidate data and capacity."""
import argparse
import json
from pathlib import Path
import pandas as pd
from Code.CreateData.generate import generate
from Code.CreateData.reference_data import load_gsq_pool, ROOT, PARTITIONS, select_partition_tasks
from Code.Experiment.environment import default_user_allocation
from Code.Experiment.publication_protocols import PUBLICATION_PROTOCOLS
from Code.Method.dgsq import DGSQTD


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=['intel', 'metro'])
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--config', type=Path, default=ROOT/'configs/default.json')
    p.add_argument('--split', choices=PARTITIONS, default='validation')
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--tasks', type=int)
    p.add_argument('--users', type=int)
    p.add_argument('--recruit-count', type=int)
    p.add_argument('--rho', type=float)
    p.add_argument('--enforce-money', action='store_true')
    p.add_argument('--save-logs', action='store_true')
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    for key in ('seeds', 'tasks', 'users', 'recruit_count', 'rho'):
        value = getattr(a, key)
        if value is not None:
            c[key] = value
    em = c['datasets'][a.dataset]['emax']
    rows = []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in c['seeds']:
        t, indices = select_partition_tasks(a.dataset, c['tasks'], seed, a.split)
        d = generate(t, c['users'], c['rho'], seed, gold_pool=load_gsq_pool(a.dataset))
        d['source_pool_row'] = indices
        mask = default_user_allocation(len(t), c['users'], c['recruit_count'], seed)
        for method in ('DGSQ-TD', 'DGSQ-TD-random-recruit'):
            protocol = PUBLICATION_PROTOCOLS[method]
            s, frame, events, gsqs, _ = protocol.run(
                DGSQTD(c, em, seed), d, mask, total_slots=False,
                enforce_money=a.enforce_money)
            rows.append(dict(dataset=a.dataset, data_split=a.split,
                             experiment='recruitment_control', method=method,
                             recruitment='external_uniform' if protocol.external_allocation else 'native_reputation',
                             seed=seed, users=c['users'], recruit_count=min(c['users'], c['recruit_count']),
                             rho=c['rho'], status='ok', **s))
            if a.save_logs:
                folder = a.out.parent/(a.out.stem+'_logs')/str(seed)/method
                folder.mkdir(parents=True, exist_ok=True)
                frame['source_pool_row'] = indices[frame['task'].to_numpy(dtype=int)-1]
                frame.to_csv(folder/'predictions.csv', index=False)
                events.loc[events.gsq==0, ['task', 'user']].to_csv(folder/'recruitment.csv', index=False)
                events.to_csv(folder/'payments.csv', index=False)
                gsqs.to_csv(folder/'gsq.csv', index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__=='__main__':
    main()

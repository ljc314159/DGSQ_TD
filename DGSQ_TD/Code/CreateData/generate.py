"""Algorithm 3, Eqs. 35–37. Separate random streams for observations and attacks."""
import argparse
from pathlib import Path
import numpy as np
from Code.CreateData.reference_data import select_partition_tasks, PARTITIONS, SPLIT_SEED, load_gsq_pool
from Code.CreateData.generate_data import generate as generate_observations

def generate(truth, users, rho, seed, collusion=0., *, gold_pool):
    truth = np.asarray(truth, dtype=float)
    gold_truth, gold_rows = gold_pool
    gold_truth = np.asarray(gold_truth, dtype=float)
    gold_rows = np.asarray(gold_rows, dtype=int)
    if (gold_truth.ndim != 1 or len(gold_truth) < 2 or not np.isfinite(gold_truth).all()
            or gold_rows.shape != gold_truth.shape or len(np.unique(gold_rows)) != len(gold_rows)):
        raise ValueError('Expected at least two independently reserved GSQ records with unique row IDs')
    if not 0 <= collusion <= 1:
        raise ValueError('Invalid collusion fraction')
    reports, mu, intensity, S = generate_observations(truth, users, rho, seed)
    gold_scale = np.maximum(abs(gold_truth), .01*S)
    attack = np.random.default_rng(np.random.SeedSequence([seed,91]))
    g = np.random.default_rng(np.random.SeedSequence([seed,17]))
    order_rng = np.random.default_rng(np.random.SeedSequence([seed,18]))
    gold = gold_truth[:,None] + g.normal(mu, rho*gold_scale[:,None]*intensity, size=(len(gold_truth),users))
    initial_index = int(order_rng.integers(len(gold_truth)))
    initial_truth = float(gold_truth[initial_index])
    initial = gold[initial_index].copy()
    remaining = np.delete(np.arange(len(gold_truth)), initial_index)
    gold_order = np.column_stack([order_rng.permutation(remaining) for _ in range(users)])
    colluders=attack.choice(users,size=int(round(users*collusion)),replace=False)
    if len(colluders):
        reports[:,colluders]=np.median(reports[:,colluders],axis=1)[:,None]+attack.uniform(.1*S,.3*S,size=(len(truth),1))+attack.normal(0,.01*S,size=(len(truth),len(colluders)))
    return dict(truth=truth,reports=reports,gold_truth=gold_truth,gold_source_pool_row=gold_rows,
                gold_reports=gold,gold_order=gold_order,initial_gold_index=initial_index,
                initial_truth=initial_truth,initial_reports=initial,mu=mu,intensity=intensity,scale=S,colluders=colluders)


def save(data,path):
    Path(path).parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(path,**data)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['intel', 'metro'], required=True)
    p.add_argument('--truth')
    p.add_argument('--output', required=True)
    p.add_argument('--users', type=int, default=10)
    p.add_argument('--tasks', type=int, default=500)
    p.add_argument('--rho', type=float, default=.2)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--collusion', type=float, default=0)
    p.add_argument('--split', choices=PARTITIONS, default='validation')
    a = p.parse_args()
    t, indices = select_partition_tasks(a.dataset, a.tasks, a.seed, a.split, a.truth)
    d = generate(t, a.users, a.rho, a.seed, a.collusion, gold_pool=load_gsq_pool(a.dataset, a.truth))
    d['source_pool_row'] = indices
    d['data_split'] = a.split
    d['split_seed'] = SPLIT_SEED
    save(d, a.output)

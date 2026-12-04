"""Semi-synthetic sensing data generation, Algorithm 3, Eqs. (35)–(36)."""
import argparse
from pathlib import Path
import numpy as np
from Code.CreateData.reference_data import DATA_DIR, DATASETS as REFERENCE_DATASETS, load_partition, select_tasks, PARTITIONS, SPLIT_SEED

DATASETS = {'IntelLab': 'intel', 'Metro': 'metro'}


def generate(truth, users, rho, seed):
    truth = np.asarray(truth, dtype=np.float64)
    if truth.ndim != 1 or not len(truth) or not np.isfinite(truth).all():
        raise ValueError('Ground truths must be a finite nonempty vector.')
    if users < 1 or rho < 0 or not np.isfinite(rho):
        raise ValueError('Invalid user count or noise factor.')
    S = np.mean(np.abs(truth))
    if S <= 0:
        raise ValueError('Ground truths must have positive mean absolute value.')
    rng = np.random.default_rng(seed)
    mu, intensity = np.empty(users), np.empty(users)
    reports = np.empty((len(truth), users))
    magnitude = np.maximum(np.abs(truth), 0.01 * S)
    for i in range(users):
        mu[i] = rng.uniform(-0.05 * S, 0.05 * S)
        intensity[i] = rng.uniform(0.5, 1.5)
        sigma = rho * intensity[i] * magnitude
        reports[:, i] = truth + rng.normal(mu[i], sigma)
    return reports, mu, intensity, S


def build(pool, tasks, users, seeds, factors, output, *, source_rows=None, split=None):
    if not 0 < tasks <= len(pool):
        raise ValueError('Task count exceeds the reference pool.')
    # Independent task-selection stream; common task sequence across noise factors.
    selected = [select_tasks(pool, tasks, seed) for seed in seeds]
    truth = np.stack([x[0] for x in selected])
    indices = np.stack([x[1] for x in selected])
    if source_rows is not None:
        indices = np.asarray(source_rows)[indices - 1]
    observations = np.empty((len(factors), len(seeds), tasks, users))
    mu = np.empty((len(seeds), users))
    intensity = np.empty_like(mu)
    scale = np.empty(len(seeds))
    for j, seed in enumerate(seeds):
        for k, rho in enumerate(factors):
            obs, bias, lam, S = generate(truth[j], users, rho, int(seed))
            observations[k, j] = obs
            mu[j], intensity[j], scale[j] = bias, lam, S
    np.savez_compressed(output, reports=observations, truth=truth,
                        source_pool_row=indices, mu=mu, intensity=intensity, S=scale,
                        data_split=split if split is not None else 'explicit_pool', split_seed=SPLIT_SEED if split else -1,
                        seeds=seeds, rho=factors, task_id=np.arange(1, tasks+1),
                        user_id=np.arange(1, users+1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input-dir', type=Path, default=DATA_DIR)
    p.add_argument('--output-dir', type=Path, default=Path('generated'))
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--tasks', nargs='+', type=int, default=[500])
    p.add_argument('--users', type=int, default=10)
    p.add_argument('--seeds', nargs='+', type=int, default=[17])
    p.add_argument('--rho', nargs='+', type=float, default=[0.10])
    p.add_argument('--split', choices=PARTITIONS, default='validation')
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for name in a.datasets:
        dataset = DATASETS[name]
        pool, rows = load_partition(dataset, a.split, a.input_dir / REFERENCE_DATASETS[dataset][0])
        for tasks in a.tasks:
            output = a.output_dir / f'{name}_{a.split}_M{tasks}_I{a.users}.npz'
            build(pool, tasks, a.users, np.array(a.seeds), np.array(a.rho), output, source_rows=rows, split=a.split)
            print(output.name, flush=True)

if __name__ == '__main__':
    main()

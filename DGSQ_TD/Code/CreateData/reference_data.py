"""Reference pool loading and reproducible task selection."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data' / 'processed'
DATASETS = {'intel': ('IntelLab.csv', 'temperature')}


def pool_path(dataset, path=None):
    return Path(path) if path is not None else DATA_DIR / DATASETS[dataset][0]


def pool_sha256(dataset, path=None):
    return hashlib.sha256(pool_path(dataset, path).read_bytes()).hexdigest()


def load_pool(dataset, path=None):
    _, column = DATASETS[dataset]
    file = pool_path(dataset, path)
    frame = pd.read_csv(file, float_precision="round_trip")
    if column in frame:
        values = frame[column].to_numpy(dtype=float)
    elif path is not None and 'truth' in frame:
        values = frame['truth'].to_numpy(dtype=float)
    else:
        raise ValueError(f'{file}: expected {column} or an explicit truth column')
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Reference pool must be nonempty and finite.')
    return np.round(values, 4) if dataset == 'intel' else values


def select_tasks(pool, tasks, seed):
    if not 0 < tasks <= len(pool):
        raise ValueError('Task count must be within the reference pool size.')
    indices = (np.arange(len(pool)) if tasks == len(pool) else
               np.random.default_rng(np.random.SeedSequence([int(seed), 1])).choice(
                   len(pool), tasks, replace=False))
    return pool[indices], indices + 1

# Fixed once for every replication; independent of the experiment seed.
SPLIT_SEED = 42
TRAIN_FRACTION = 0.8
GSQ_FRACTION = 0.1
PARTITIONS = ('train', 'validation')


def split_rows(size):
    """Return disjoint one-based original CSV row IDs, in original row order."""
    n_gold = int(size * GSQ_FRACTION)
    n_regular = size - n_gold
    n_train = int(n_regular * TRAIN_FRACTION)
    if n_gold < 2 or not 0 < n_train < n_regular:
        raise ValueError('Reference pool too small for train, validation and GSQ partitions.')
    order = np.random.default_rng(SPLIT_SEED).permutation(size) + 1
    return {'gsq': np.sort(order[:n_gold]),
            'train': np.sort(order[n_gold:n_gold+n_train]),
            'validation': np.sort(order[n_gold+n_train:])}


def load_gsq_pool(dataset, path=None):
    full = load_pool(dataset, path)
    rows = split_rows(len(full))['gsq']
    return full[rows - 1], rows


def load_partition(dataset, split='validation', path=None):
    """Use only one partition; the returned row IDs refer to the full input CSV."""
    if split not in PARTITIONS:
        raise ValueError(f'Expected one of {PARTITIONS}, got {split!r}.')
    full = load_pool(dataset, path)
    rows = split_rows(len(full))[split]
    return full[rows - 1], rows


def select_partition_tasks(dataset, tasks, seed, split='validation', path=None):
    pool, rows = load_partition(dataset, split, path)
    truth, local_rows = select_tasks(pool, tasks, seed)
    return truth, rows[local_rows - 1]

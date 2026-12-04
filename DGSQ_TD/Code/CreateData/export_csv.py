"""Export an experimental run to CSV with separate reference truths."""
import argparse
from pathlib import Path
import numpy as np


def export(input_file, seed, rho, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(input_file, allow_pickle=False) as d:
        j = int(np.flatnonzero(d['seeds'] == seed).item())
        k = int(np.flatnonzero(np.isclose(d['rho'], rho)).item())
        t, u = d['task_id'], d['user_id']
        prefix = f'{Path(input_file).stem}_seed{seed}_rho{rho:.2f}'
        np.savetxt(output_dir / f'{prefix}_reports.csv', np.column_stack([t, d['reports'][k, j]]),
                   delimiter=',', header='task_id,'+','.join(f'user_{i:02d}' for i in u), comments='',
                   fmt=['%d']+['%.17g']*len(u))
        np.savetxt(output_dir / f'{prefix}_truth.csv', np.column_stack([t, d['source_pool_row'][j], d['truth'][j]]),
                   delimiter=',', header='task_id,source_pool_row,truth', comments='', fmt=['%d','%d','%.17g'])
        np.savetxt(output_dir / f'{prefix}_user_parameters.csv', np.column_stack([u, d['mu'][j], d['intensity'][j]]),
                   delimiter=',', header='user_id,mu,lambda', comments='', fmt=['%d','%.17g','%.17g'])

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--rho', type=float, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    export(a.input, a.seed, a.rho, a.output_dir)

"""Export reproducible train/validation splits and the reserved GSQ row IDs."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from Code.CreateData.reference_data import (DATA_DIR, DATASETS, SPLIT_SEED,
                            TRAIN_FRACTION, GSQ_FRACTION, load_pool, pool_sha256, split_rows)


def export_splits(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'seed': SPLIT_SEED, 'train_fraction': round((1-GSQ_FRACTION)*TRAIN_FRACTION, 12),
                'validation_fraction': round((1-GSQ_FRACTION)*(1-TRAIN_FRACTION), 12),
                'regular_train_fraction': TRAIN_FRACTION, 'gsq_fraction': GSQ_FRACTION, 'row_index': '1-based original CSV data row',
                'method': 'numpy default_rng(seed).permutation, sorted within partitions',
                'datasets': {}}
    for dataset, (filename, column) in DATASETS.items():
        values = load_pool(dataset)
        entry = {'source': f'data/processed/{filename}', 'source_sha256': pool_sha256(dataset),
                 'source_count': len(values), 'partitions': {}}
        for split, rows in split_rows(len(values)).items():
            if split == 'gsq':
                data = values[rows - 1]
                entry['partitions'][split] = {'source_pool_rows': rows.tolist(), 'count': len(rows),
                    'mean': float(data.mean()), 'std_ddof0': float(data.std())}
                continue
            target = output / split / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            data = values[rows - 1]
            pd.DataFrame({'source_pool_row': rows, column: data}).to_csv(target, index=False, float_format='%.4f' if dataset == 'intel' else '%.17g')
            entry['partitions'][split] = {'file': f'{split}/{filename}', 'count': len(rows),
                'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                'mean': float(data.mean()), 'std_ddof0': float(data.std())}
        manifest['datasets'][dataset] = entry
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=DATA_DIR.parent / 'splits')
    a = p.parse_args()
    print(json.dumps(export_splits(a.out), indent=2))

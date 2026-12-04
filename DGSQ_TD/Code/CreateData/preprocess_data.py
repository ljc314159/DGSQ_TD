import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from Code.CreateData.reference_data import split_rows

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / 'data' / 'raw'
PROCESSED_DIR = ROOT / 'data' / 'processed'
SPLIT_DIR = ROOT / 'data' / 'splits'
REFERENCE_SIZE = 10000
PARTITION_SIZES = {
    'train': 7200,
    'validation': 1800,
    'gsq': 1000,
}
DATASETS = {
    'intel': ('IntelLab.csv', 'IntelLab.csv', 'temperature'),
    'metro': ('Metro_Interstate_Traffic_Volume.csv', 'Metro.csv', 'traffic_volume'),
}


def dataset_paths(dataset):
    raw_file, output_file, column = DATASETS[dataset]
    source = RAW_DIR / raw_file
    target = PROCESSED_DIR / output_file
    return source, target, column


def read_raw_data(source, column):
    if not source.is_file():
        raise FileNotFoundError(source)
    header = pd.read_csv(source, nrows=0)
    if column not in header.columns:
        raise ValueError(column)
    frame = pd.read_csv(
        source,
        usecols=[column],
        dtype={column: str},
    )
    return frame.loc[:, [column]].copy()


def remove_invalid_values(frame, column):
    numeric = pd.to_numeric(frame[column], errors='coerce')
    valid_mask = np.isfinite(numeric.to_numpy(dtype=float))
    clean_frame = frame.loc[valid_mask].copy()
    clean_values = numeric.loc[valid_mask].copy()
    if clean_frame.empty:
        raise ValueError(column)
    return clean_frame, clean_values


def calculate_outlier_bounds(values, factor):
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError(factor)
    quartiles = values.quantile([0.25, 0.75])
    lower_quartile = float(quartiles.loc[0.25])
    upper_quartile = float(quartiles.loc[0.75])
    spread = upper_quartile - lower_quartile
    lower_bound = lower_quartile - factor * spread
    upper_bound = upper_quartile + factor * spread
    return lower_bound, upper_bound


def remove_extreme_outliers(frame, values, factor):
    lower_bound, upper_bound = calculate_outlier_bounds(values, factor)
    lower_mask = values >= lower_bound
    upper_mask = values <= upper_bound
    retained_mask = lower_mask & upper_mask
    retained = frame.loc[retained_mask].copy()
    return retained.reset_index(drop=True)


def select_reference_values(frame, seed):
    available_count = len(frame)
    if available_count < REFERENCE_SIZE:
        raise ValueError((available_count, REFERENCE_SIZE))
    generator = np.random.default_rng(seed)
    selected_indices = generator.choice(
        available_count,
        size=REFERENCE_SIZE,
        replace=False,
    )
    selected = frame.iloc[selected_indices].copy()
    return selected.reset_index(drop=True)


def validate_reference(reference, column):
    if list(reference.columns) != [column]:
        raise ValueError(reference.columns.tolist())
    if len(reference) != REFERENCE_SIZE:
        raise ValueError(len(reference))
    values = pd.to_numeric(reference[column], errors='coerce')
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(column)


def build_partition_rows(reference):
    partitions = split_rows(len(reference))
    combined_rows = []
    for name, expected_size in PARTITION_SIZES.items():
        rows = partitions[name]
        if len(rows) != expected_size:
            raise ValueError((name, len(rows)))
        if np.any(rows < 1) or np.any(rows > len(reference)):
            raise ValueError(name)
        combined_rows.append(rows)
    all_rows = np.concatenate(combined_rows)
    expected_rows = np.arange(1, len(reference) + 1)
    if not np.array_equal(np.sort(all_rows), expected_rows):
        raise ValueError('source_pool_row')
    return partitions


def build_partition_frames(reference, partitions):
    frames = {}
    for name in PARTITION_SIZES:
        rows = partitions[name]
        subset = reference.iloc[rows - 1].copy()
        subset.reset_index(drop=True, inplace=True)
        subset.insert(0, 'source_pool_row', rows)
        frames[name] = subset
    return frames


def save_reference(reference, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    reference.to_csv(target, index=False)


def save_partitions(frames, filename):
    for name, subset in frames.items():
        directory = SPLIT_DIR / name
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / filename
        subset.to_csv(target, index=False)


def preprocess_dataset(dataset, seed=42, outlier_factor=3.0):
    source, target, column = dataset_paths(dataset)
    raw_frame = read_raw_data(source, column)
    clean_frame, numeric_values = remove_invalid_values(raw_frame, column)
    filtered_frame = remove_extreme_outliers(
        clean_frame,
        numeric_values,
        outlier_factor,
    )
    reference = select_reference_values(filtered_frame, seed)
    validate_reference(reference, column)
    partition_rows = build_partition_rows(reference)
    partition_frames = build_partition_frames(reference, partition_rows)
    save_reference(reference, target)
    save_partitions(partition_frames, target.name)
    return reference


def preprocess_datasets(dataset, seed, outlier_factor):
    selected_datasets = list(DATASETS) if dataset == 'all' else [dataset]
    references = {}
    for name in selected_datasets:
        references[name] = preprocess_dataset(name, seed, outlier_factor)
    return references


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['intel', 'metro', 'all'], default='all')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--outlier-factor', type=float, default=3.0)
    return parser.parse_args()


def main():
    args = parse_args()
    preprocess_datasets(args.dataset, args.seed, args.outlier_factor)


if __name__ == '__main__':
    main()

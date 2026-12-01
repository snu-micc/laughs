import multiprocessing as mp
from functools import partial
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def _process_chunk(rows, transform_value):
    return [transform_value(value) for value in rows]


def transform_column(
    values,
    transform_value,
    *,
    workers=16,
    chunk_size=100,
    progress_desc="Processing",
):
    workers = workers or 16
    n_values = len(values)

    if n_values <= chunk_size or workers <= 1:
        return [transform_value(value) for value in tqdm(values, desc=progress_desc)]

    chunks = [values[i : i + chunk_size] for i in range(0, n_values, chunk_size)]
    worker = partial(_process_chunk, transform_value=transform_value)
    results = []
    with mp.Pool(processes=workers) as pool:
        for chunk_result in tqdm(
            pool.imap(worker, chunks),
            total=len(chunks),
            desc=f"{progress_desc} (workers={workers})",
        ):
            results.extend(chunk_result)
    return results


def transform_csv_columns(
    *,
    input_path,
    source_cols,
    transform_value,
    output_suffix,
    workers=16,
    progress_desc="Processing",
    output_path=None,
):
    input_path = Path(input_path)
    output_path = Path(output_path) if output_path else input_path.with_name(input_path.stem + output_suffix)

    df = pd.read_csv(input_path, encoding="utf-8")
    print(f"Loaded {len(df)} rows from {input_path}")

    missing = [column for column in source_cols if column not in df.columns]
    if missing:
        raise ValueError(f"Column(s) not found in CSV: {missing}  (available: {list(df.columns)})")

    for column in source_cols:
        output_column = column + output_suffix
        print(f"\n{progress_desc} column '{column}' -> '{output_column}'")
        df[output_column] = transform_column(
            df[column].tolist(),
            transform_value,
            workers=workers,
            progress_desc=progress_desc,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\nSaved to {output_path}")
    return output_path

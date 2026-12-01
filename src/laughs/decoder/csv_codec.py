from functools import partial

import pandas as pd

from laughs.common import transform_column, transform_csv_columns

from .laughs_decoder import decode_laughs


def decode_laughs_value(value, mode: str = "stereo") -> str:
    if pd.isna(value) or str(value).strip() == "":
        return ""

    value = str(value).strip()
    try:
        return decode_laughs(value, mode=mode)
    except Exception as exc:
        return f"<error:{type(exc).__name__}: {exc}>"

def decode_column(values, workers=16, chunk_size=100, mode: str = "stereo"):
    return transform_column(
        values,
        partial(decode_laughs_value, mode=mode),
        workers=workers,
        chunk_size=chunk_size,
        progress_desc="Decoding",
    )


def decode_csv(input_path, laughs_cols, workers=16, mode: str = "stereo"):
    return transform_csv_columns(
        input_path=input_path,
        source_cols=laughs_cols,
        transform_value=partial(decode_laughs_value, mode=mode),
        output_suffix="_smiles",
        workers=workers,
        progress_desc="Decoding",
    )

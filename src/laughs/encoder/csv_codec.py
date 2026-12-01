from functools import partial

import pandas as pd

from laughs.common import transform_column, transform_csv_columns

from .laughs_encoder import encode_smiles


def encode_smiles_value(value, mode: str = "stereo") -> str:
    if pd.isna(value) or str(value).strip() == "":
        return ""

    value = str(value).strip()
    parts = value.split(".")
    encoded_parts = []
    for smiles in parts:
        smiles = smiles.strip()
        if not smiles:
            continue
        try:
            encoded_parts.append(encode_smiles(smiles, mode=mode))
        except Exception as exc:
            encoded_parts.append(f"<error:{type(exc).__name__}: {exc}>")
    return ".".join(encoded_parts)

def encode_column(values, workers=16, chunk_size=100, mode: str = "stereo"):
    return transform_column(
        values,
        partial(encode_smiles_value, mode=mode),
        workers=workers,
        chunk_size=chunk_size,
        progress_desc="Encoding",
    )


def encode_csv(input_path, smiles_cols, workers=16, mode: str = "stereo"):
    return transform_csv_columns(
        input_path=input_path,
        source_cols=smiles_cols,
        transform_value=partial(encode_smiles_value, mode=mode),
        output_suffix="_laughs",
        workers=workers,
        progress_desc="Encoding",
    )

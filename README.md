# LAUGHS

LAUGHS is a hierarchical named-moiety representation for large language models.

The encoder converts SMILES to LAUGHS. The decoder converts LAUGHS back to SMILES.

## Installation

Run from the repository root:

```bash
python -m pip install .
```

Requires Python 3.10 or newer and RDKit `2026.03.5`.

## Usage

### Single molecule

#### Functions

```python
from laughs.encoder import encode_smiles
from laughs.decoder import decode_laughs

laughs_text = encode_smiles("CCO")  # ethane ( at C1 hydroxy )
smiles_text = decode_laughs(laughs_text)  # CCO
```

#### Classes

```python
from laughs import LaughsEncoder, LaughsDecoder

encoder = LaughsEncoder()
decoder = LaughsDecoder()
laughs_text = encoder.to_laughs("C[C@H](N)C(=O)O")
smiles = decoder.to_smiles(laughs_text)  # C[C@H](N)C(=O)O
```

#### CLI

```bash
laughs encode-smiles "C[C@H](N)C(=O)O"
laughs decode-laughs "ethane ( at C1 _S amino1 ) ( at C1 carboxylic )"
```

### CSV files

CSV input and output always use UTF-8. Save these ChEMBL 36 examples as
`input.csv`.

```csv
chembl_id,smiles
CHEMBL503643,CCOC(=O)c1cc2cc(C(=O)O)ccc2[nH]1
CHEMBL499520,O=C(Nc1ncc(F)s1)[C@H](CC1CCOCC1)c1ccc(S(=O)(=O)C2CC2)cc1
```

#### Functions

```python
from laughs.encoder import encode_csv
from laughs.decoder import decode_csv

encoded_path = encode_csv("input.csv", smiles_cols=["smiles"])
decoded_path = decode_csv(encoded_path, laughs_cols=["smiles_laughs"])
```

#### CLI

```bash
# Creates input_laughs with a new smiles_laughs column.
laughs encode-csv -i input.csv -s smiles

# Creates input_laughs_smiles with a new smiles_laughs_smiles column.
laughs decode-csv -i input_laughs -s smiles_laughs
```

Both interfaces keep the original columns and add the converted columns.
The Python functions return the output path. Output filenames do not have a `.csv` extension.

## Modes and options

### Stereochemistry

Both encoder and decoder support `mode="stereo"` (default) and `mode="non"`. Stereo mode preserves stereochemistry, including `_R`/`_S` and `_E`/`_Z` annotations. Non-stereo mode discards stereochemistry irreversibly.

Pass `mode` to the Python functions or class constructors, or use `--mode` in the CLI. This also applies to CSV conversions.

```python
text = encode_smiles("C[C@H](N)C(=O)O", mode="non")
smiles = decode_laughs(text, mode="non")  # CC(N)C(=O)O
```

```bash
laughs encode-smiles --mode non "C[C@H](N)C(=O)O"
```

### CSV options

| Python argument | CLI option | Default | Description |
| --- | --- | --- | --- |
| `input_path` | `-i`, `--input` | Required | Input CSV path. |
| `smiles_cols` | `-s`, `--smiles-cols` | Required | SMILES columns for encoding. |
| `laughs_cols` | `-s`, `--laughs-cols` | Required | LAUGHS columns for decoding. |
| `workers` | `-w`, `--workers` | `16` | Number of worker processes. |

To convert multiple columns, pass a list to `smiles_cols` or `laughs_cols`, or
provide multiple names after `-s`. For example, `-s smiles canonical_smiles`.
Run `laughs <command> --help` for command-specific CLI options.

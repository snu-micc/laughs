import argparse
from pathlib import Path

from laughs.encoder import encode_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laughs encode-csv",
        description="Encode SMILES columns in a CSV.",
    )
    parser.add_argument("-i", "--input", required=True, help="Input CSV path")
    parser.add_argument("-s", "--smiles-cols", nargs="+", required=True, help="SMILES column names")
    parser.add_argument("-w", "--workers", type=int, default=16, help="Worker count")
    parser.add_argument("--mode", choices=("non", "stereo"), default="stereo",
                        help="Stereochemistry handling")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    encode_csv(input_path=Path(args.input), smiles_cols=args.smiles_cols, workers=args.workers,
                mode=args.mode)


if __name__ == "__main__":
    main()

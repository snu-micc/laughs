import argparse
from pathlib import Path

from laughs.decoder import decode_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laughs decode-csv",
        description="Decode LAUGHS columns in a CSV.",
    )
    parser.add_argument("-i", "--input", required=True, help="Input CSV path")
    parser.add_argument("-s", "--laughs-cols", nargs="+", required=True, help="LAUGHS column names")
    parser.add_argument("-w", "--workers", type=int, default=16, help="Worker count")
    parser.add_argument("--mode", choices=("non", "stereo"), default="stereo",
                        help="Stereochemistry handling")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    decode_csv(input_path=Path(args.input), laughs_cols=args.laughs_cols, workers=args.workers,
                mode=args.mode)


if __name__ == "__main__":
    main()

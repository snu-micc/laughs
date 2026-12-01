import argparse
from pathlib import Path

from laughs.encoder import validate_encoder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laughs validate-encoder",
        description="Validate encoder output against ground-truth LAUGHS.",
    )
    parser.add_argument("-i", "--input", default="data/ver5_BBBP.csv", help="CSV with SMILES and LAUGHS columns")
    parser.add_argument("-o", "--output", default="data", help="Directory for validation outputs")
    parser.add_argument("-n", "--show-failures", type=int, default=5, help="Number of examples to print")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print mismatch and error details")
    parser.add_argument("--mode", choices=("non", "stereo"), default="stereo",
                        help="Stereochemistry handling")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_encoder(
        input_path=Path(args.input),
        output_dir=Path(args.output),
        show_failures=args.show_failures,
        verbose=args.verbose,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()

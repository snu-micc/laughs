import argparse

from laughs.encoder import encode_smiles


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laughs encode-smiles",
        description="Encode SMILES into LAUGHS.",
    )
    parser.add_argument("smiles", nargs="+", help="SMILES string to encode")
    parser.add_argument("--mode", choices=("non", "stereo"), default="stereo",
                        help="Stereochemistry handling")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    smiles_value = " ".join(args.smiles).strip()
    print(encode_smiles(smiles_value, mode=args.mode))


if __name__ == "__main__":
    main()

import argparse

from laughs.decoder import decode_laughs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laughs decode-laughs",
        description="Decode LAUGHS into SMILES.",
    )
    parser.add_argument("laughs", nargs="+", help="LAUGHS string to decode")
    parser.add_argument("--mode", choices=("non", "stereo"), default="stereo",
                        help="Stereochemistry handling")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    laughs_value = " ".join(args.laughs).strip()
    print(decode_laughs(laughs_value, mode=args.mode))


if __name__ == "__main__":
    main()

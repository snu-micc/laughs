import argparse

from . import decode_csv as decode_csv_cli
from . import decode_laughs as decode_laughs_cli
from . import encode_csv as encode_csv_cli
from . import encode_smiles as encode_smiles_cli
from . import validate_encoder as validate_encoder_cli


SUBCOMMANDS = {
    "encode-smiles": encode_smiles_cli.main,
    "decode-laughs": decode_laughs_cli.main,
    "encode-csv": encode_csv_cli.main,
    "decode-csv": decode_csv_cli.main,
    "validate-encoder": validate_encoder_cli.main,
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="laughs",
        description="CLI entrypoint for the laughs package.",
    )
    parser.add_argument(
        "command",
        choices=SUBCOMMANDS,
        help="Command to run.",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the selected command.",
    )
    parsed = parser.parse_args(argv)
    return SUBCOMMANDS[parsed.command](parsed.args)


if __name__ == "__main__":
    main()

from typing import List

from .smiles_builder import build_smiles


VALID_MODES = ('stereo', 'non')


def _split_laughs_components(laughs_text: str) -> List[str]:
    parts: List[str] = []
    current: List[str] = []
    depth = 0

    for char in str(laughs_text):
        if char == "{":
            depth += 1
            current.append(char)
        elif char == "}":
            depth -= 1
            current.append(char)
        elif char == "." and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)

    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def decode_laughs(laughs_text: str, mode: str = 'stereo') -> str:
    """Convert a LAUGHS string, including multi-fragment inputs, into SMILES."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")

    smiles_parts = [build_smiles(part, mode=mode) for part in _split_laughs_components(laughs_text)]
    return ".".join(smiles_parts)


class LaughsDecoder:
    def __init__(self, mode: str = 'stereo'):
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
        self.mode = mode

    def to_smiles(self, laughs: str) -> str:
        """Decode a LAUGHS string into a SMILES string."""
        return decode_laughs(laughs, mode=self.mode)

    def to_smiles_batch(self, laughs_list: List[str]) -> List[str]:
        return [self.to_smiles(l) for l in laughs_list]

    def __call__(self, laughs: str) -> str:
        return self.to_smiles(laughs)

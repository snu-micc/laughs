from typing import List

from .structures import FragmentSystem, set_debug
from .writer import LAUGHSWriter


VALID_MODES = ('non', 'stereo')


def encode_smiles(smiles: str, mode: str = 'stereo') -> str:
    """Encode a SMILES string into LAUGHS.

    Args:
        smiles: input SMILES string.
        mode: 'stereo' (default) — R/S/E/Z descriptors emitted as
            `_R`/`_S`/`_E`/`_Z` tokens. 'non' — stereochemistry stripped.
            The decoder has always defaulted to 'stereo'; the encoder
            defaulting the other way meant a bare `encode_smiles(smi)` fed
            into a bare `decode_laughs(text)` silently lost stereochemistry.
    """
    return LaughsEncoder(mode=mode).to_laughs(smiles)


class LaughsEncoder:
    def __init__(self, debug: bool = False, mode: str = 'stereo'):
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
        self.mode = mode
        self.preserve_stereo = (mode == 'stereo')
        set_debug(debug)

    def to_laughs(self, smiles: str) -> str:
        """Encode a SMILES string into its LAUGHS representation.

        Args:
            smiles (str): The SMILES string to encode.
        Returns:
            str: The LAUGHS representation of the molecule.

        Pipeline: SMILES -> FragmentSystem (fragmenter + builder) -> LAUGHSWriter -> LAUGHS
        """
        components = [part.strip() for part in str(smiles).split('.') if part.strip()]

        if not components:
            return ""

        if len(components) == 1:
            fragment_system = FragmentSystem(
                components[0], preserve_stereo=self.preserve_stereo
            )
            writer = LAUGHSWriter(fragment_system, mode=self.mode)
            return writer.write()

        encoded_components: List[str] = []
        for component in components:
            fragment_system = FragmentSystem(
                component, preserve_stereo=self.preserve_stereo
            )
            writer = LAUGHSWriter(fragment_system, mode=self.mode)
            encoded_components.append(writer.write())

        return ".".join(encoded_components)

    def to_laughs_batch(self, smiles_list: List[str]) -> List[str]:
        """Encode a batch of SMILES strings into LAUGHS representations.

        Args:
            smiles_list (List[str]): List of SMILES strings to encode.
        Returns:
            List[str]: List of LAUGHS representations.
        """
        return [self.to_laughs(smi) for smi in smiles_list]

    def __call__(self, smiles: str) -> str:
        """Allow encoder to be called as a function."""
        return self.to_laughs(smiles)
        

        

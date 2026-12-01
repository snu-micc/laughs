from rdkit import Chem


_PERIODIC_TABLE = Chem.GetPeriodicTable()


ELEMENT_SYMBOLS = frozenset(
    _PERIODIC_TABLE.GetElementSymbol(atomic_num)
    for atomic_num in range(1, 119)
)


ATOMIC_NUMBERS = {
    symbol: _PERIODIC_TABLE.GetAtomicNumber(symbol)
    for symbol in ELEMENT_SYMBOLS
}


# Aromatic ring support should stay conservative. These are the only atoms
# currently handled by the LAUGHS ring aromaticity heuristics.
AROMATIC_RING_SYMBOLS = frozenset({"C", "N", "O", "S", "Se"})


# Conservative default valence caps used by decoder-side attachment heuristics.
# These are not meant to be a full valence model; they only cover the atoms that
# LAUGHS currently needs to place bonds without over-connecting raw/ring nodes.
MAX_VALENCE_BY_ATOMIC_NUM = {
    ATOMIC_NUMBERS["H"]: 1,
    ATOMIC_NUMBERS["B"]: 3,
    ATOMIC_NUMBERS["C"]: 4,
    ATOMIC_NUMBERS["N"]: 3,
    ATOMIC_NUMBERS["O"]: 2,
    ATOMIC_NUMBERS["F"]: 1,
    ATOMIC_NUMBERS["Si"]: 4,
    ATOMIC_NUMBERS["P"]: 5,
    ATOMIC_NUMBERS["S"]: 6,
    ATOMIC_NUMBERS["Cl"]: 1,
    ATOMIC_NUMBERS["Br"]: 1,
    ATOMIC_NUMBERS["I"]: 1,
    ATOMIC_NUMBERS["Se"]: 6,
    ATOMIC_NUMBERS["As"]: 3,
    ATOMIC_NUMBERS["Sb"]: 3,
    ATOMIC_NUMBERS["Bi"]: 3,
    ATOMIC_NUMBERS["Sn"]: 4,
    ATOMIC_NUMBERS["Pt"]: 4,
    ATOMIC_NUMBERS["Au"]: 2,
    ATOMIC_NUMBERS["V"]: 4,
    ATOMIC_NUMBERS["Zr"]: 4,
}


def atomic_number_for_symbol(symbol: str, default: int = 6) -> int:
    return ATOMIC_NUMBERS.get(symbol, default)


def max_valence_for_atomic_num(atomic_num: int, default: int = 4) -> int:
    return MAX_VALENCE_BY_ATOMIC_NUM.get(atomic_num, default)


# Group 13 is electron-deficient: it is a *negative* charge that opens an extra
# bonding slot there (borate B- is four-coordinate), the mirror image of N/O/S
# where a positive charge is what spends the lone pair.
ELECTRON_DEFICIENT_ATOMIC_NUMS = frozenset(
    ATOMIC_NUMBERS[symbol] for symbol in ("B", "Al", "Ga", "In", "Tl")
)


def bond_budget_for_atom(atomic_num: int, formal_charge: int,
                         default: int = 4) -> int:
    """Largest total bond order the atom may carry at this formal charge."""
    base = max_valence_for_atomic_num(atomic_num, default)
    if atomic_num in ELECTRON_DEFICIENT_ATOMIC_NUMS:
        return base - formal_charge
    return base + formal_charge

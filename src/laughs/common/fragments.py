"""Vocabulary and naming rules shared by the encoder and the decoder.

`encoder/patterns.py` holds SMARTS for FINDING a fragment in a molecule;
`decoder/templates.py` holds SMILES for BUILDING one from its name. Those are
opposite jobs and their tables stay apart. What both sides need is the layer
above: which names exist, what kind of thing each names, how a name changes
between parent and child position, and how an annotation is spelled.

That layer used to live in `encoder/patterns.py`, which left the decoder
importing from the encoder in seven places for things that are not encoding at
all. It lives here now; `encoder.patterns` and `encoder.utils` re-export every
name, so existing call sites on both sides keep working unchanged.
"""

import re

from rdkit import Chem


def strip_suffix(name: str) -> str:
    """Remove the duplicate-instance suffix (`_1`, `_2`, …) from a fragment
    name, returning the fragment TYPE name.

    The fragmenter keys its result dict by fragment name, so a molecule with
    several fragments of the same type gets `hydroxy`, `hydroxy_1`, … Those
    suffixes are internal bookkeeping and never reach the LAUGHS output.
    """
    return re.sub(r'_\d+$', '', name)


# Fragments whose decoder template builds some atoms already charged. For
# these the encoder writes the DIFFERENCE from the template, so an atom that
# is actually neutral needs an explicit `charge+0`.
#
# `phosphate` is the only one: its template is `[O-]P([O-])([O-])=O`, the
# IUPAC species PO4(3-). Both the writer (which decides what to emit) and the
# locant pass (which must give those oxygens addressable numbers) ask here, so
# the rule lives in one place.
TEMPLATE_CHARGED_FRAGMENTS = {'phosphate', 'nitro'}


def template_charged_atoms(frag_name: str, mol) -> dict:
    """``{local_atom_idx: charge the template gives it}`` for one fragment."""
    if mol is None or strip_suffix(frag_name) not in TEMPLATE_CHARGED_FRAGMENTS:
        return {}
    charged = {}
    base = strip_suffix(frag_name)
    if base == 'nitro':
        # `nitro` is R-[N+](=O)[O-]. Protonate that oxygen and it goes neutral
        # while the nitrogen stays +1, so the difference is one `charge+0` on
        # the O. That used to be a name of its own — `nitro_acid`, briefly
        # `aci-nitro` — which was wrong twice over: aci-nitro is the NEUTRAL
        # C=N tautomer, and the encoder never routed nitric acid there anyway
        # (`nitro` claims the [O-] first, leaving `nitro ( at N hydroxy )`).
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == 'N':
                charged[atom.GetIdx()] = 1
            elif (atom.GetSymbol() == 'O'
                    and all(bond.GetBondType() == Chem.BondType.SINGLE
                            for bond in atom.GetBonds())):
                charged[atom.GetIdx()] = -1
        return charged

    for atom in mol.GetAtoms():
        if atom.GetSymbol() != 'O':
            continue
        if any(bond.GetBondType() != Chem.BondType.SINGLE
               for bond in atom.GetBonds()):
            continue
        # Every substitutable oxygen is listed, so the locant pass can number
        # all three and each clause addresses a distinct one. An oxygen
        # carrying a substituent (a cut marked by a dummy atom) defaults to
        # NEUTRAL though: a second bond leaves no room for the charge, and the
        # decoder works that out for itself rather than being told.
        substituted = any(nbr.GetAtomicNum() == 0
                          for nbr in atom.GetNeighbors())
        charged[atom.GetIdx()] = 0 if substituted else -1
    return charged


def charge_token(charge, explicit_zero: bool = False) -> str:
    """Render a signed formal charge as its LAUGHS token: ``charge+1``,
    ``charge-2``, … Returns '' for zero / None.

    Replaces the older ``cation<N>`` / ``anion<N>`` spelling. The annotation
    describes the formal charge ON AN ATOM, so naming it after the ionic
    species ("cation") was inaccurate — an atom inside a neutral zwitterion
    is not a cation. The sign carries the same information without the
    misleading term, and keeps the vocabulary consistent with the other
    atom annotations (`mass<N>`, `radical<N>`).

    Position and scoping rules are unchanged:
    ``atom → mass<N> → radical<N> → charge<±N> → _R/_S/_E/_Z``.

    ``explicit_zero`` renders a neutral atom as ``charge+0`` instead of saying
    nothing. Only fragments whose decoder template creates an atom already
    charged need this — `phosphate` builds its three oxygens as ``[O-]``, so
    "this one is neutral" is real information there, while everywhere else a
    silent atom is neutral by default and ``charge+0`` would be noise.
    """
    if not charge:
        return 'charge+0' if explicit_zero else ''
    charge = int(charge)
    return f"charge{'+' if charge > 0 else '-'}{abs(charge)}"

# Number words for fold notation
FOLD_WORDS = {
    2: "twofold",
    3: "threefold",
    4: "fourfold",
    5: "fivefold",
    6: "sixfold",
    7: "sevenfold",
    8: "eightfold",
    9: "ninefold",
    10: "tenfold",
}

# Fragments whose NAME already says a double bond is there, so writing
# `double` on the bond to the parent would only repeat the name.
#
# Each of these carries exactly one double bond — guaranteed by its SMARTS
# (`oxo` is X1 with v2, `imido` is a neutral X2 nitrogen, `methylidene<N>` is X3
# with v4, `ethenylidene`'s middle carbon is X2 with two double bonds). So the
# only thing left to state is WHICH bond it is, and the convention is:
#
#     the double bond is the bond to the PARENT unless `double` says otherwise
#
# `double` is then reserved for its one real job: pointing at a bond that is
# NOT the parent bond. That happens for methylidene2/methylidene3, whose carbon has
# two or three neighbours — in 21% of them the double bond runs down to a child
# and the child's clause carries the `double`. The edge to the parent is SINGLE
# in that case, so this set never suppresses it.
#
# Membership is also what routes an E/Z descriptor to the right place. With no
# `double` token to attach to, `_write_node` emits the letter AFTER the
# fragment name (`imido _Z`) instead of before it (`double _Z imido`), which is
# the unambiguous position: the slot before a fragment name already belongs to
# the PARENT atom's configuration (`at C1 _S amino1`), and a letter left there
# without `double` is read as that instead, silently losing the geometry.
IMPLICIT_DOUBLE_BOND = {
    # Terminal heteroatoms: one connection, so the parent is the only candidate
    "oxo", "thioxo", "imido", "selenoxo", "imine", "ketenimine",
    # sp2 carbons. `methylidene1` has a single heavy neighbour and is as
    # unambiguous as `oxo`; `methylidene2`/`methylidene3` fall back on the
    # parent-by-default convention above.
    "methylidene1", "methylidene2", "methylidene3",
    # The exocyclic half of a ring allene. Its X2 carbon needs two double
    # bonds: one is the fragment's own `( at C1 - C2 double )`, so the other
    # has nowhere to go but the parent.
    "ethenylidene",
}
IMPLICIT_TRIPLE_BOND = {
    "ethynyl", 'nitrido'  # terminal C≡C (not needed currently, for future use)
}

# Symmetric linkers: fragments where each port connects to exactly one substituent
# and the structure is symmetric, so via/at notation is not needed
SYMMETRIC_LINKERS = {
    "ether", "thioether", "hydrazino", "peroxy", "disulfide"
}

# Functional groups with multiple heteroatom connection points
# These always need "via" notation to specify which atom is connected
# Note: carboxylic/thiocarboxylic excluded (only one port - the carbonyl C)
MULTI_PORT_FUNCTIONAL_GROUPS = {
    "amide", "thioamide", "urea", "thiourea", "selenoamide",
    "ester", "thioester", "dithioester",
    "carbonate", "carbamate",
    "phosphonic",
    "imine", "ketenimine", "iminium",
    "hydroxyamino", "hydroxyimino",
    "hydrazono",
    "azo",
}

RING_FRAGMENTS = {
    # Aromatic rings
    "benzene", "pyridine", "pyridinium", "pyrylium", "thiopyrylium",
    "pyran", "furan", "pyrrole", "thiophene",
    "cyclopentadiene",
    # Cycloalkanes
    "cyclohexane", "cyclopentane", "cyclobutane", "cyclopropane",
    # Saturated heterocycles
    "piperidine", "pyrrolidine", "oxane",
}

CARBON_CHAIN_FRAGMENTS = {
    # Alkanes
    "methyl1", "methyl2", "methyl3", "methyl4",
    "ethyl", "propyl", "butyl", "pentyl", "hexyl",
    "heptyl", "octyl", "nonyl", "decyl",
    "undecyl", "dodecyl", "tridecyl", "tetradecyl", "pentadecyl",
    "hexadecyl", "heptadecyl", "octadecyl", "nonadecyl", "icosyl",
    # Alkenes. One name per chain length: the double-bond position lives in
    # the internal-bond clause, not the name (see FUNCTIONAL_GROUP_SMARTS).
    "ethenyl", "propenyl", "butenyl",
    "pentenyl",
    "hexenyl",
    "heptenyl",
    "octenyl",
    "nonenyl",
    "decenyl",
    # Alkynes
    "ethynyl", "propynyl", "butynyl", "pentynyl", "hexynyl",
    "heptynyl", "octynyl", "nonynyl", "decynyl",
    # Mixed unsaturation: a chain carrying both a double and a triple bond.
    # IUPAC spells this `-enyne` (hex-1-en-5-yne), so the child form is
    # `-enynyl`. Needs at least four carbons to hold both bonds.
    "butenynyl", "pentenynyl", "hexenynyl", "heptenynyl", "octenynyl", "nonenynyl", "decenynyl",
    # Cumulated dienes
    "allenyl", "ethenylidene",
    # # Branched
    # "iso-propyl", "tert-butyl",
}

def get_fragment_type(name: str) -> str:
    base_name = strip_suffix(name)

    if base_name in RING_FRAGMENTS:
        return 'ring'
    elif base_name in CARBON_CHAIN_FRAGMENTS:
        return 'carbon_chain'
    elif re.fullmatch(r'chain\d+', base_name):
        return 'carbon_chain'

    # Parent-form carbon chain names such as octane/octene/octyne are not
    # listed directly in CARBON_CHAIN_FRAGMENTS, but they normalize to child
    # forms via PARENT_TO_CHILD. Decode-time classification must recognize both
    # forms consistently.
    child_name = PARENT_TO_CHILD.get(base_name)
    if child_name in CARBON_CHAIN_FRAGMENTS:
        return 'carbon_chain'
    else:
        return 'functional_group'


# Parent (root/intermediate) to Child (substituent) name mapping
# When a fragment is used as a child, its name changes
PARENT_TO_CHILD = {
    # Aromatic rings
    "benzene": "phenyl",
    "pyridine": "pyridyl",
    "pyridinium": "pyridiniumyl",
    "pyrylium": "pyryliumyl",
    "thiopyrylium": "thiopyryliumyl",
    "pyran": "pyranyl",
    "furan": "furyl",
    "pyrrole": "pyrrolyl",
    "thiophene": "thienyl",
    "cyclopentadiene": "cyclopentadienyl",
    
    # Cycloalkanes
    "cyclohexane": "cyclohexyl",
    "cyclopentane": "cyclopentyl",
    "cyclobutane": "cyclobutyl",
    "cyclopropane": "cyclopropyl",
    
    # Saturated heterocycles
    "piperidine": "piperidyl",
    "pyrrolidine": "pyrrolidinyl",
    "oxane": "oxanyl",
    
    # Amines (parent form) -> Amino (child form)
    "amine1": "amino1",
    "amine2": "amino2",
    "amine3": "amino3",
    "imine" : "imino",
    # methyl AZIDE (the compound) vs AZIDO-benzene (the substituent prefix).
    # The free ion is a separate name, `azide_ion`.
    "azide" : "azido",

    # Phosphine variants (parent form) -> Phosphino variants (child form)
    "phosphine": "phosphino",
    "phosphorane": "phosphoranyl",

    # Methane variants (parent form) -> Methyl variants (child form)
    "methane1": "methyl1",
    "methane2": "methyl2",
    "methane3": "methyl3",
    "methane4": "methyl4",
    
    # Alkanes (parent form) -> Alkyl (child form)
    "ethane": "ethyl",
    "propane": "propyl",
    "butane": "butyl",
    "pentane": "pentyl",
    "hexane": "hexyl",
    "heptane": "heptyl",
    "octane": "octyl",
    "nonane": "nonyl",
    "decane": "decyl",
    "undecane": "undecyl",
    "dodecane": "dodecyl",
    "tridecane": "tridecyl",
    "tetradecane": "tetradecyl",
    "pentadecane": "pentadecyl",
    "hexadecane": "hexadecyl",
    "heptadecane": "heptadecyl",
    "octadecane": "octadecyl",
    "nonadecane": "nonadecyl",
    "icosane": "icosyl",
    
    # Alkenes (parent form) -> Alkenyl (child form)
    "ethene": "ethenyl",
    "propene": "propenyl",
    "butene": "butenyl",
    "pentene": "pentenyl",
    "hexene": "hexenyl",
    "heptene": "heptenyl",
    "octene": "octenyl",
    "nonene": "nonenyl",
    "decene": "decenyl",

    # Allene (cumulated diene)
    "allene": "allenyl",


    # Mixed unsaturation (parent) -> child
    "butenyne": "butenynyl",
    "pentenyne": "pentenynyl",
    "hexenyne": "hexenynyl",
    "heptenyne": "heptenynyl",
    "octenyne": "octenynyl",
    "nonenyne": "nonenynyl",
    "decenyne": "decenynyl",

    # Alkynes (parent form) -> Alkynyl (child form)
    "ethyne": "ethynyl",
    "propyne": "propynyl",
    "butyne": "butynyl",
    "pentyne": "pentynyl",
    "hexyne": "hexynyl",
    "heptyne": "heptynyl",
    "octyne": "octynyl",
    "nonyne": "nonynyl",
    "decyne": "decynyl",
}

# Reverse mapping: Child to Parent
CHILD_TO_PARENT = {v: k for k, v in PARENT_TO_CHILD.items()}


def to_child_name(name: str) -> str:
    """Convert parent name to child name if applicable."""
    return PARENT_TO_CHILD.get(name, name)


def to_parent_name(name: str) -> str:
    """Convert child name to parent name if applicable."""
    return CHILD_TO_PARENT.get(name, name)

"""templates.py — Fragment template database for LAUGHS decoder

Maps fragment names → SMILES templates with locant-to-atom mappings.
Fragment name sets and mappings come from common/fragments.py; element
templates are derived from encoder/patterns.py.

locant rules:
  atoms[0] = locant 1,  atoms[1] = locant 2, ...
  Ring: a heteroatom, if present, takes locant 1 (N1, O1, S1)
  Chain: C1 = the first carbon
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import re

from ..common.fragments import (
    PARENT_TO_CHILD,
    CHILD_TO_PARENT,
    strip_suffix,
)
# The one genuinely cross-package import: element templates are DERIVED from
# the encoder's bare-atom SMARTS so the two sides cannot drift on which
# elements exist. See `_build_element_templates`.
from ..encoder.patterns import FUNCTIONAL_GROUP_SMARTS


# ═══════════════════════════════════════════════════════════
#  FragmentTemplate
# ═══════════════════════════════════════════════════════════

@dataclass
class FragmentTemplate:
    """Template for a fragment: SMILES + locant-ordered atom list."""
    name: str           # lookup name
    smiles: str         # SMILES template
    atoms: List[str]    # element symbols in locant order (index 0 = locant 1)
    fragment_type: str  # "ring" | "carbon_chain" | "functional_group"


# ═══════════════════════════════════════════════════════════
#  Ring Templates
# ═══════════════════════════════════════════════════════════
# atoms[0] = locant 1 (heteroatom first, if present)

_RING_TEMPLATES: Dict[str, Tuple[str, List[str]]] = {
    # 6-membered aromatic
    "benzene":         ("C1=CC=CC=C1",  ["C","C","C","C","C","C"]),
    "pyridine":        ("N1=CC=CC=C1",  ["N","C","C","C","C","C"]),
    "pyridinium":      ("[N+]1=CC=CC=C1", ["N","C","C","C","C","C"]),
    "pyrylium":        ("[O+]1=CC=CC=C1", ["O","C","C","C","C","C"]),
    "thiopyrylium":    ("[S+]1=CC=CC=C1", ["S","C","C","C","C","C"]),
    "pyran":           ("O1C=CC=CC1",   ["O","C","C","C","C","C"]),
    # 5-membered
    "furan":           ("O1C=CC=C1",    ["O","C","C","C","C"]),
    "pyrrole":         ("N1C=CC=C1",    ["N","C","C","C","C"]),
    "thiophene":       ("S1C=CC=C1",    ["S","C","C","C","C"]),
    "cyclopentadiene": ("C1=CC=CC1",    ["C","C","C","C","C"]),
    # Cycloalkanes
    "cyclohexane":     ("C1CCCCC1",     ["C","C","C","C","C","C"]),
    "cyclopentane":    ("C1CCCC1",      ["C","C","C","C","C"]),
    "cyclobutane":     ("C1CCC1",       ["C","C","C","C"]),
    "cyclopropane":    ("C1CC1",        ["C","C","C"]),
    # Saturated heterocycles
    "piperidine":      ("N1CCCCC1",     ["N","C","C","C","C","C"]),
    "pyrrolidine":     ("N1CCCC1",      ["N","C","C","C","C"]),
    "oxane":           ("O1CCCCC1",     ["O","C","C","C","C","C"]),
}


# ═══════════════════════════════════════════════════════════
#  Carbon Chain Templates  (programmatic generation)
# ═══════════════════════════════════════════════════════════

_CHAIN_PREFIXES = [
    ("meth", 1), ("eth", 2), ("prop", 3), ("but", 4), ("pent", 5),
    ("hex", 6), ("hept", 7), ("oct", 8), ("non", 9), ("dec", 10),
    ("undec", 11), ("dodec", 12), ("tridec", 13), ("tetradec", 14),
    ("pentadec", 15), ("hexadec", 16), ("heptadec", 17), ("octadec", 18),
    ("nonadec", 19), ("icos", 20),
]


def _build_chain_templates() -> Dict[str, Tuple[str, List[str]]]:
    """Generate carbon chain templates for alkanes, alkenes, alkynes."""
    t: Dict[str, Tuple[str, List[str]]] = {}

    for prefix, n in _CHAIN_PREFIXES:
        atoms = ["C"] * n

        # ─── alkane (parent) / alkyl (child) ─────
        if prefix == "meth":
            t["methane"] = ("C", ["C"])
            for i in range(1, 5):
                t[f"methane{i}"] = ("C", ["C"])
                t[f"methyl{i}"]  = ("C", ["C"])
        else:
            smi = "C" * n
            t[prefix + "ane"] = (smi, list(atoms))
            t[prefix + "yl"]  = (smi, list(atoms))

        # ─── alkene / alkenyl, alkyne / alkynyl ─────
        # Only up to C10, and only the unpositioned name. The encoder names an
        # unsaturated chain by its CONTENT (`_unsaturated_chain_name`, stems
        # C2..C10) and states every multiple bond in its own
        # `( at Cn - Cm double )` clause, so the position never rides in the
        # name. The generator used to emit `hex3ene`, `icos10enyl` and 160
        # more siblings — every one of them unreachable, since no pattern
        # produces that spelling. The double bond sits at C1-C2 here purely as
        # a starting point; the internal-bond clauses move it.
        if 2 <= n <= 10:
            ene = "C=C" + "C" * (n - 2)
            t[prefix + "ene"]  = (ene, list(atoms))
            t[prefix + "enyl"] = (ene, list(atoms))

            yne = "C#C" + "C" * (n - 2)
            t[prefix + "yne"]  = (yne, list(atoms))
            t[prefix + "ynyl"] = (yne, list(atoms))

    # ─── cumulated dienes ─────
    t["allene"]       = ("C=C=C", ["C", "C", "C"])
    t["allenyl"]      = ("C=C=C", ["C", "C", "C"])
    t["ethenylidene"] = ("C=C",   ["C", "C"])

    # ─── branched ─────
    t["tert-butyl"] = ("C(C)(C)C", ["C", "C", "C", "C"])
    t["iso-propyl"] = ("C(C)C",    ["C", "C", "C"])

    return t


_CHAIN_TEMPLATES: Dict[str, Tuple[str, List[str]]] = _build_chain_templates()


# Locant-order overrides for templates whose template-SMILES atom ordering
# doesn't match the encoder's locant convention. Each entry maps a base
# template name → list[int] where entry[i] is the template atom index that
# carries locant (i+1). The default mapping (locant 1 = atom 0, locant 2 =
# atom 1, ...) is used when a template has no entry here.
#
# Branched alkyl fragments need this because:
#   • encoder fragment_node._atom_locants assigns locants in sorted local
#     idx order (no `primary_atom_idx` when the fragment is the root or has
#     substituents on every carbon), so the first methyl C is C1, the
#     central CH is C2, and the second methyl is C3 — central is NOT first.
#   • decoder template `C(C)C` puts the central atom at SMILES atom 0, so
#     the naive `locant N = atoms[N-1]` would label central as C1.
#   • Fixing the SMILES order would break the default-attachment fallback
#     (atoms_list[0]), which depends on atom 0 being the chemically correct
#     anchor (central C for iso-propyl, central C for tert-butyl).
# Swapping locants 1↔2 aligns the conventions without disturbing default
# attachment.
_LOCANT_OVERRIDES: Dict[str, List[int]] = {
    "iso-propyl": [1, 0, 2],
    "tert-butyl": [1, 0, 2, 3],
}


def get_locant_override(name: str) -> Optional[List[int]]:
    """Return the locant→atom-position override list for a template name,
    or None if the default sequential mapping should be used."""
    return _LOCANT_OVERRIDES.get(name) or _LOCANT_OVERRIDES.get(strip_suffix(name))


def _build_generic_chain_template(name: str) -> Optional[Tuple[str, List[str]]]:
    match = re.fullmatch(r'chain(\d+)', name)
    if not match:
        return None

    length = int(match.group(1))
    if length < 1:
        return None

    smiles = "C" * length
    atoms = ["C"] * length
    return smiles, atoms


# ═══════════════════════════════════════════════════════════
#  Functional Group Templates
# ═══════════════════════════════════════════════════════════

_FG_TEMPLATES: Dict[str, Tuple[str, List[str]]] = {
    # ── Oxo / thioxo ──────────────────────
    "oxo":              ("O",             ["O"]),
    # Oxyl radical R-O• — terminal O with 1 unpaired electron, single
    # bond to its parent. The radical is baked into the template SMILES
    # so the writer doesn't need an explicit `radical1` annotation.
    "oxyl":             ("[O]",           ["O"]),
    "thioxo":           ("S",             ["S"]),
    "imido":           ("N",             ["N"]),
    'nitrido':         ("N",             ["N"]),
    "selenoxo":        ("[Se]",          ["Se"]),
    # ── Carbonyl family ───────────────────
    "formaldehyde":     ("C=O",           ["C", "O"]),
    "aldehyde":         ("C=O",           ["C", "O"]),
    "carbonyl":         ("C=O",           ["C", "O"]),
    "thioformaldehyde": ("C=S",           ["C", "S"]),
    "thioaldehyde":     ("C=S",           ["C", "S"]),
    "thiocarbonyl":     ("C=S",           ["C", "S"]),
    # ── Carboxylic acid derivatives ───────
    "carboxylic":       ("C(=O)O",        ["C", "O", "O"]),
    "thiocarboxylic":   ("C(=S)O",        ["C", "S", "O"]),
    "ester":            ("C(=O)O",        ["C", "O", "O"]),
    "thioester":        ("C(=S)O",        ["C", "S", "O"]),
    "dithioester":      ("C(=S)S",        ["C", "S", "S"]),
    "carbonate":        ("OC(O)=O",       ["O", "C", "O", "O"]),
    "carbamate":        ("NC(O)=O",       ["N", "C", "O", "O"]),
    # ── Amide family ─────────────────────
    "amide":            ("C(=O)N",        ["C", "O", "N"]),
    "thioamide":        ("C(=S)N",        ["C", "S", "N"]),
    "urea":             ("NC(=O)N",       ["N", "C", "O", "N"]),
    "thiourea":         ("NC(=S)N",       ["N", "C", "S", "N"]),
    "selenoamide":      ("C(=[Se])N",     ["C", "Se", "N"]),
    # ── Sulfur groups ────────────────────
    "sulfonyl":         ("S(=O)=O",       ["S", "O", "O"]),
    "sulfonic":         ("S(=O)(=O)O",    ["S", "O", "O", "O"]),
    "sulfinyl":         ("S=O",           ["S", "O"]),
    "disulfide":        ("SS",            ["S", "S"]),
    # ── Phosphorus groups ────────────────
    "phosphonic":       ("P(=O)(O)O",     ["P", "O", "O", "O"]),
    # One name for the whole phosphate skeleton; deprotonation is annotated
    # with `charge-1` on the oxygens. The template leads with the linker O
    # because the encoder's SMARTS matches that O as the port atom, so
    # attaching at the default first atom gives R-O-P(=O)(O)O rather than an
    # over-coordinated R-P(=O)(O)(O)O.
    # =O written LAST so the per-element ordinals O1/O2/O3 land on the three
    # substitutable oxygens and the double-bonded one takes O4.
    # Chains carrying BOTH a double and a triple bond. The internal-bond
    # clauses state every bond, so the positions baked in here are only a
    # starting point.
    "butenyne":         ('C=CC#C', ["C", "C", "C", "C"]),
    "pentenyne":        ('C=CC#CC', ["C", "C", "C", "C", "C"]),
    "hexenyne":         ('C=CC#CCC', ["C", "C", "C", "C", "C", "C"]),
    "heptenyne":        ('C=CC#CCCC', ["C", "C", "C", "C", "C", "C", "C"]),
    "octenyne":         ('C=CC#CCCCC', ["C", "C", "C", "C", "C", "C", "C", "C"]),
    "nonenyne":         ('C=CC#CCCCCC', ["C", "C", "C", "C", "C", "C", "C", "C", "C"]),
    "decenyne":         ('C=CC#CCCCCCC', ["C", "C", "C", "C", "C", "C", "C", "C", "C", "C"]),
    "phosphate":        ("[O-]P([O-])([O-])=O", ["O", "P", "O", "O", "O"]),
    "thiophosphoryl":   ("P=S",           ["P", "S"]),
    "phosphoryl":       ("P=O",           ["P", "O"]),
    "phosphorane":      ("P",             ["P"]),
    # ── Nitrogen groups ──────────────────
    "nitro":            ("[N+](=O)[O-]",  ["N", "O", "O"]),
    "nitroso":          ("N=O",           ["N", "O"]),
    "cyano":            ("C#N",           ["C", "N"]),
    "isocyano":         ("[N+]#[C-]",     ["N", "C"]),
    "imine":            ("C=N",           ["C", "N"]),
    "imino":            ("C=N",           ["C", "N"]),
    "carbodiimide":     ("N=C=N",         ["N", "C", "N"]),
    "isocyanate":       ("N=C=O",         ["N", "C", "O"]),
    "ketenimine":       ("N=C",           ["N", "C"]),
    # Ketene H2C=C=O — 3-atom cumulene. The first C is the substituent
    # attachment point (the encoder's SMARTS now claims the full C=C=O,
    # so the template has to mirror it).
    "ketene":           ("C=C=O",         ["C", "C", "O"]),
    "carbon_dioxide":   ("O=C=O",         ["O", "C", "O"]),
    "azo":              ("N=N",           ["N", "N"]),
    "hydrazono":        ("NN",            ["N", "N"]),
    "hydrazino":        ("NN",            ["N", "N"]),
    "peroxy":           ("OO",            ["O", "O"]),
    "hydroxyimino":     ("NO",            ["N", "O"]),
    "hydroxyamino":     ("NO",            ["N", "O"]),
    # ── Simple heteroatoms ───────────────
    "ether":            ("O",             ["O"]),
    "thioether":        ("S",             ["S"]),
    "amine1":           ("N",             ["N"]),
    "amine2":           ("N",             ["N"]),
    "amine3":           ("N",             ["N"]),
    "amino1":           ("N",             ["N"]),
    "amino2":           ("N",             ["N"]),
    "amino3":           ("N",             ["N"]),
    "hydroxy":          ("O",             ["O"]),
    "thiol":            ("S",             ["S"]),
    # ── Halogens ─────────────────────────
    "fluoro":           ("F",             ["F"]),
    "chloro":           ("Cl",            ["Cl"]),
    "bromo":            ("Br",            ["Br"]),
    "iodo":             ("I",             ["I"]),
    # ── Charged groups (anions / cations / zwitterions) ──
    # Anions
    "sulfonate":        ("S(=O)(=O)[O-]",  ["S", "O", "O", "O"]),
    "carboxylate":      ("C(=O)[O-]",      ["C", "O", "O"]),
    "nitrate":          ("[O-][N+](=O)=O", ["O", "N", "O", "O"]),
    "oxido":            ("[O-]",            ["O"]),
    "sulfido":          ("[S-]",            ["S"]),
    "oxide":            ("[O-2]",           ["O"]),
    "sulfide":          ("[S-2]",           ["S"]),
    # Isotope-labelled hydrogen as a bare substituent atom. Encoder
    # prefers these short names over the generic "hydrogen mass<N>" form.
    "deuterium":        ("[2H]",            ["H"]),
    "tritium":          ("[3H]",            ["H"]),
    # Cations — ammonium variants (mirror the amine1/2/3 patterns; ammonium = free NH4+)
    "ammonium":         ("[NH4+]",          ["N"]),
    "ammonium1":        ("[NH3+]",          ["N"]),
    "ammonium2":        ("[NH2+]",          ["N"]),
    "ammonium3":        ("[NH+]",           ["N"]),
    "ammonium4":        ("[N+]",            ["N"]),
    # Iminium (charged imine)
    "iminium":          ("C=[N+]",          ["C", "N"]),
    # Other onium cations
    "oxonium":          ("[O+]",            ["O"]),
    "sulfonium":        ("[S+]",            ["S"]),
    "phosphonium":      ("[P+]",            ["P"]),
    "iodonium":         ("[I+]",            ["I"]),
    "diazonium":        ("[N+]#N",          ["N", "N"]),
    # Zwitterions
    # `azide` (and its child form `azido`) is the N3 unit of a compound, so
    # its first N is neutral — either holding an H, as in HN3, or bonded to
    # whatever it substitutes. The free anion is `azide_ion`, whose first N
    # carries the charge instead; that is why it cannot share this template.
    "azide":            ("N=[N+]=[N-]",    ["N", "N", "N"]),
    "azide_ion":        ("[N-]=[N+]=[N-]", ["N", "N", "N"]),
    "diazo":            ("C=[N+]=[N-]",    ["C", "N", "N"]),
    # ── Counter ions (single-molecule / standalone) ──
    # Tier 1
    "chloride":             ("[Cl-]",                       ["Cl"]),
    "bromide":              ("[Br-]",                       ["Br"]),
    "hexafluorophosphate":  ("F[P-](F)(F)(F)(F)F",          ["F", "P", "F", "F", "F", "F", "F"]),
    "tetrafluoroborate":    ("F[B-](F)(F)F",                ["F", "B", "F", "F", "F"]),
    "triflate":             ("[O-]S(=O)(=O)C(F)(F)F",       ["O", "S", "O", "O", "C", "F", "F", "F"]),
    # Tier 2
    "iodide":               ("[I-]",                        ["I"]),
    "fluoride":             ("[F-]",                        ["F"]),
    "hydroxide":            ("[OH-]",                       ["O"]),
    "proton":               ("[H+]",                        ["H"]),
    "hydride":              ("[H-]",                        ["H"]),
    # ── Small molecules ──────────────────
    "ammonia":          ("N",             ["N"]),
    "water":            ("O",             ["O"]),
    "sulfane":          ("S",             ["S"]),
    "phosphine":        ("P",             ["P"]),
    "silane":           ("[Si]",          ["Si"]),
    "borane":           ("B",             ["B"]),
    "boron1":           ("B",             ["B"]),
    "boron2":           ("B",             ["B"]),
    "boron3":           ("B",             ["B"]),
    # ── Methylidene (sp2 C) ──────────────
    "methylidene1":       ("C",             ["C"]),
    "methylidene2":       ("C",             ["C"]),
    "methylidene3":       ("C",             ["C"]),
    # ── Small molecules ──────────────────
    # H2 / O2 / N2 used to sit here under the names hydrogen / oxygen /
    # nitrogen. Those names now belong to the bare atoms and are built by
    # _build_element_templates() below.
    "sulfur_trioxide":  ("O=S(=O)=O",    ["O", "S", "O", "O"]),
}


# ═══════════════════════════════════════════════════════════
#  Unified Template Registry
# ═══════════════════════════════════════════════════════════

# The two SMARTS shapes patterns.py uses for element names:
#   metals      `[Mg;!R]`        — the element in any bonding state
#   non-metals  `[C;D0;H0;+0]`   — the element as a lone, bare atom
#   hydrogen    `[#1;D0;+0]`     — same, written by atomic number because a
#                                  bare `[H]` in SMARTS is the H-COUNT
#                                  primitive, not a hydrogen atom
# Both rebuild to the same thing: one neutral bracket atom.
_ELEMENT_SMARTS_FORMS = (
    re.compile(r'\[([A-Z][a-z]?);!R;H0\]'),
    re.compile(r'\[([A-Z][a-z]?);D0;H0;\+0\]'),
    re.compile(r'\[0#1;\+0\]'),
)


def _build_element_templates() -> Dict[str, Tuple[str, List[str]]]:
    """Derive one template per element-named fragment from the SMARTS table.

    Every such entry is a single-atom SMARTS whose only content is the element
    itself, so the decoder template is fully determined by it. Deriving instead
    of restating keeps the two tables from drifting when an element is added.

    The rebuilt atom is NEUTRAL on purpose: charge travels as a separate
    `charge<±N>` annotation, so `[Mg+2]` decodes from
    `magnesium ( at Mg charge+2 )` rather than from the name alone.

    Radical electrons need no annotation either. RDKit fills a bracket atom's
    unused valence slots itself, and it does so identically for the source
    `[C]` and the rebuilt `[C]` — which is what makes suppressing `radical<N>`
    on bare atoms lossless (see writer._is_bare_atom).
    """
    out: Dict[str, Tuple[str, List[str]]] = {}
    for name, smarts in FUNCTIONAL_GROUP_SMARTS.items():
        # Several elements carry a second SMARTS variant for their homonuclear
        # diatomic (`nitrogen` also matches each N of N#N). Only the bare-atom
        # form determines the template — one neutral atom — and the diatomic
        # is built from two of them, so scanning every variant is right and
        # the first that looks like a lone element wins.
        variants = smarts if isinstance(smarts, (list, tuple)) else (smarts,)
        for variant in variants:
            if not isinstance(variant, str):
                continue
            matched = False
            for form in _ELEMENT_SMARTS_FORMS:
                m = form.fullmatch(variant)
                if m:
                    symbol = m.group(1) if m.groups() else 'H'
                    out[name] = (f'[{symbol}]', [symbol])
                    matched = True
                    break
            if matched:
                break
    return out


_METAL_TEMPLATES: Dict[str, Tuple[str, List[str]]] = _build_element_templates()


_ALL: Dict[str, Tuple[str, List[str], str]] = {}

for _n, (_s, _a) in _RING_TEMPLATES.items():
    _ALL[_n] = (_s, _a, "ring")

for _n, (_s, _a) in _METAL_TEMPLATES.items():
    _ALL[_n] = (_s, _a, "functional_group")

for _n, (_s, _a) in _CHAIN_TEMPLATES.items():
    _ALL[_n] = (_s, _a, "carbon_chain")

for _n, (_s, _a) in _FG_TEMPLATES.items():
    _ALL[_n] = (_s, _a, "functional_group")

# child-form ring names (phenyl, pyridyl, ...) → same template as parent
for _parent, _child in PARENT_TO_CHILD.items():
    if _parent in _RING_TEMPLATES and _child not in _ALL:
        _s, _a = _RING_TEMPLATES[_parent]
        _ALL[_child] = (_s, _a, "ring")


# ═══════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════

def get_template(name: str) -> Optional[FragmentTemplate]:
    """Look up fragment template by name.

    Resolution order:
      1. exact match
      2. child→parent mapping (phenyl → benzene)
      3. parent→child mapping (benzene → phenyl)
      4. strip suffix, retry
    """
    # 1) exact
    entry = _ALL.get(name)
    if entry:
        s, a, ft = entry
        return FragmentTemplate(name, s, list(a), ft)

    generic_chain = _build_generic_chain_template(name)
    if generic_chain:
        s, a = generic_chain
        return FragmentTemplate(name, s, list(a), "carbon_chain")

    # 2) child → parent
    parent = CHILD_TO_PARENT.get(name)
    if parent:
        entry = _ALL.get(parent)
        if entry:
            s, a, ft = entry
            return FragmentTemplate(name, s, list(a), ft)

    # 3) parent → child
    child = PARENT_TO_CHILD.get(name)
    if child:
        entry = _ALL.get(child)
        if entry:
            s, a, ft = entry
            return FragmentTemplate(name, s, list(a), ft)

    # 4) strip suffix and retry
    base = strip_suffix(name)
    if base != name:
        return get_template(base)

    return None


def get_smiles(name: str) -> Optional[str]:
    """Get template SMILES for a fragment name. Returns None if unknown."""
    tpl = get_template(name)
    return tpl.smiles if tpl else None
